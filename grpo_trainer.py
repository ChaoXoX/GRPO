"""
GRPO Trainer - Group Relative Policy Optimization
基于GRPO算法的大模型对齐 - GRPO训练器
"""
import os
import json
import math
import random
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from reward import CompositeReward, create_reward_function, RewardResult


logger = logging.getLogger(__name__)


@dataclass
class GRPOBatch:
    """GRPO训练批次"""
    prompts: List[str]
    prompt_ids: torch.Tensor
    prompt_mask: torch.Tensor
    responses: List[str] = None
    response_ids: torch.Tensor = None
    response_mask: torch.Tensor = None
    rewards: List[float] = None
    advantages: np.ndarray = None
    reference_log_probs: torch.Tensor = None


class GRPOTrainer:
    """
    GRPO (Group Relative Policy Optimization) Trainer
    
    核心思想：
    1. 对每个prompt采样多个response
    2. 计算每个response的奖励
    3. 使用组内奖励的均值和标准差计算优势函数
    4. 使用PPO-style clip目标更新策略
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        config,
        reward_fn: Optional[CompositeReward] = None,
        reference_model=None,
        device: str = "cuda"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        
        # 奖励函数
        self.reward_fn = reward_fn or create_reward_function(config)
        
        # 参考模型（用于KL散度）
        self.reference_model = reference_model
        if reference_model is None:
            logger.warning("No reference model provided, KL penalty will be disabled")
        
        # 统计信息
        self.global_step = 0
        self.episode_count = 0
        self.best_reward = float('-inf')
        
        # 缓存
        self.prompt_cache = {}
        
        # 训练状态
        self.is_training = False
    
    def compute_advantages(
        self,
        rewards: List[float],
        group_size: int
    ) -> np.ndarray:
        """
        计算优势函数
        
        使用组内相对奖励计算优势：
        A_i = (r_i - mean(group)) / std(group)
        
        Args:
            rewards: 所有response的奖励列表
            group_size: 每组的response数量
        
        Returns:
            优势函数数组
        """
        advantages = []
        
        # 按组计算优势
        for i in range(0, len(rewards), group_size):
            group_rewards = rewards[i:i + group_size]
            
            if len(group_rewards) < 2:
                # 单样本组，无法计算相对优势
                advantages.extend([0.0] * len(group_rewards))
                continue
            
            # 计算组内统计
            mean_reward = np.mean(group_rewards)
            
            if self.config.advantages_aggregation == "mean":
                # 减均值
                group_advantages = [r - mean_reward for r in group_rewards]
            elif self.config.advantages_aggregation == "rm_std":
                # 减均值除标准差
                std_reward = np.std(group_rewards)
                if std_reward > 1e-8:
                    group_advantages = [(r - mean_reward) / std_reward for r in group_rewards]
                else:
                    group_advantages = [0.0] * len(group_rewards)
            else:
                raise ValueError(f"Unknown aggregation: {self.config.advantages_aggregation}")
            
            # 归一化优势函数
            if self.config.advantage_norm:
                mean_adv = np.mean(group_advantages)
                std_adv = np.std(group_advantages)
                if std_adv > 1e-8:
                    group_advantages = [(a - mean_adv) / std_adv for a in group_advantages]
            
            advantages.extend(group_advantages)
        
        return np.array(advantages, dtype=np.float32)
    
    def generate_responses(
        self,
        prompts: List[str],
        num_generations: int = None
    ) -> Tuple[List[str], List[float]]:
        """
        为每个prompt生成多个response
        
        Args:
            prompts: prompt列表
            num_generations: 每个prompt生成的response数量
        
        Returns:
            (responses, rewards) 元组
        """
        num_generations = num_generations or self.config.num_generations
        all_responses = []
        all_rewards = []
        
        # 批量生成
        batch_size = self.config.per_device_train_batch_size
        
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            
            # 对每个prompt生成多个response
            for prompt in batch_prompts:
                # 重复prompt多次以生成多个response
                prompt_batch = [prompt] * num_generations
                
                # 编码
                inputs = self.tokenizer(
                    prompt_batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_prompt_length_grpo
                ).to(self.device)
                
                # 生成
                with torch.no_grad():
                    outputs = self.model.generate(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        max_new_tokens=self.config.generation_max_tokens,
                        temperature=self.config.generation_temperature,
                        top_p=self.config.generation_top_p,
                        top_k=self.config.generation_top_k,
                        do_sample=True,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                
                # 解码responses
                prompt_len = inputs.input_ids.shape[1]
                for output in outputs:
                    response_ids = output[prompt_len:]
                    response = self.tokenizer.decode(
                        response_ids,
                        skip_special_tokens=False
                    )
                    
                    # 截断response
                    if self.config.max_response_length_grpo:
                        response = response[:self.config.max_response_length_grpo]
                    
                    all_responses.append(response)
        
        # 计算奖励
        # 注意：这里需要对应的reference答案
        # 实际使用中需要从数据集中获取
        all_rewards = [0.0] * len(all_responses)  # 默认奖励
        
        return all_responses, all_rewards
    
    def compute_log_probs(
        self,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
        prompt_mask: torch.Tensor = None,
        response_mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算log概率
        
        Args:
            prompt_ids: prompt的token ids
            response_ids: response的token ids
            prompt_mask: prompt的attention mask
            response_mask: response的attention mask
        
        Returns:
            (log_probs, values) 元组
        """
        # 拼接prompt和response
        input_ids = torch.cat([prompt_ids, response_ids[:, :-1]], dim=1)
        
        # 合并mask
        if prompt_mask is not None and response_mask is not None:
            attention_mask = torch.cat([prompt_mask, response_mask[:, :-1]], dim=1)
        else:
            attention_mask = None
        
        # 前向传播
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # 计算log概率
        logits = outputs.logits  # (batch, seq, vocab)
        
        # 获取response部分的logits
        response_logits = logits[:, prompt_ids.shape[1]-1:-1, :]  # 移位对齐
        
        # 计算log概率
        log_probs = F.log_softmax(response_logits, dim=-1)
        
        # 获取目标token的log概率
        target_log_probs = log_probs.gather(
            dim=-1,
            index=response_ids.unsqueeze(-1)
        ).squeeze(-1)
        
        return target_log_probs, None
    
    def compute_kl_divergence(
        self,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
        log_probs: torch.Tensor,
        prompt_mask: torch.Tensor = None,
        response_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        计算KL散度
        
        KL(old_policy || new_policy) = sum(p * log(p/q))
        """
        if self.reference_model is None:
            return torch.tensor(0.0, device=self.device)
        
        with torch.no_grad():
            # 参考模型的log概率
            ref_log_probs, _ = self.compute_log_probs(
                prompt_ids, response_ids, prompt_mask, response_mask
            )
        
        # KL散度
        kl = (log_probs - ref_log_probs) * response_mask
        kl = kl.sum(dim=-1).mean()
        
        return kl
    
    def compute_grpo_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        kl_penalty: float = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算GRPO损失
        
        L = -E[min(r * A, clip(r) * A)] + beta * KL
        
        其中 r = exp(log_prob - old_log_prob)
        
        Args:
            log_probs: 新的log概率
            old_log_probs: 旧的log概率
            advantages: 优势函数
            response_mask: response的mask
            kl_penalty: KL惩罚系数
        
        Returns:
            (loss, metrics)
        """
        # 计算概率比
        ratio = torch.exp(log_probs - old_log_probs)
        
        # 裁剪
        clipped_ratio = torch.clamp(
            ratio,
            1 - self.config.grpo_eps,
            1 + self.config.grpo_eps
        )
        
        # 优势函数（需要与ratio对齐）
        advantages = advantages.to(log_probs.device)
        
        # PPO-style目标
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages)
        policy_loss = (policy_loss * response_mask).sum() / response_mask.sum()
        
        # KL惩罚
        kl = 0.0
        if self.reference_model is not None and kl_penalty is not None:
            kl = self.compute_kl_divergence(
                None, None, log_probs, None, response_mask
            )
            kl = kl * kl_penalty
        
        # 总损失
        total_loss = policy_loss + kl
        
        metrics = {
            'policy_loss': policy_loss.item(),
            'kl': kl.item() if isinstance(kl, torch.Tensor) else kl,
            'ratio_mean': ratio.mean().item(),
            'ratio_std': ratio.std().item(),
            'advantage_mean': advantages.mean().item(),
            'advantage_std': advantages.std().item(),
        }
        
        return total_loss, metrics
    
    def train_step(
        self,
        batch: GRPOBatch
    ) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            batch: 训练批次
        
        Returns:
            训练指标
        """
        # 生成responses（如果未提供）
        if batch.responses is None or len(batch.responses) == 0:
            prompts = batch.prompts
            responses, rewards = self.generate_responses(prompts)
            batch.responses = responses
            batch.rewards = rewards
        
        # 计算优势
        if batch.advantages is None:
            batch.advantages = self.compute_advantages(
                batch.rewards,
                self.config.num_generations
            )
        
        # 编码responses
        response_encoding = self.tokenizer(
            batch.responses,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_response_length_grpo
        ).to(self.device)
        
        response_ids = response_encoding.input_ids
        response_mask = response_encoding.attention_mask
        
        # 编码prompts
        prompt_encoding = self.tokenizer(
            batch.prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_length_grpo
        ).to(self.device)
        
        prompt_ids = prompt_encoding.input_ids
        prompt_mask = prompt_encoding.attention_mask
        
        # 扩展prompts以匹配responses数量
        # 每个prompt有num_generations个responses
        prompt_ids = prompt_ids.repeat_interleave(self.config.num_generations, dim=0)
        prompt_mask = prompt_mask.repeat_interleave(self.config.num_generations, dim=0)
        
        # 截断过长的序列
        total_len = prompt_ids.shape[1] + response_ids.shape[1]
        if total_len > self.config.max_grpo_length:
            excess = total_len - self.config.max_grpo_length
            if excess < response_ids.shape[1]:
                response_ids = response_ids[:, :-excess]
                response_mask = response_mask[:, :-excess]
        
        # 计算log概率（当前策略）
        log_probs, _ = self.compute_log_probs(
            prompt_ids, response_ids, prompt_mask, response_mask
        )
        
        # 存储旧log概率用于clip
        with torch.no_grad():
            old_log_probs = log_probs.clone()
        
        # 转换为tensor
        advantages = torch.tensor(
            batch.advantages,
            dtype=torch.float32,
            device=self.device
        )
        
        # 计算损失
        loss, metrics = self.compute_grpo_loss(
            log_probs,
            old_log_probs,
            advantages,
            response_mask,
            kl_penalty=self.config.grpo_beta
        )
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm
            )
        
        # 记录奖励
        metrics['reward_mean'] = np.mean(batch.rewards)
        metrics['reward_std'] = np.std(batch.rewards)
        
        return metrics
    
    def evaluate(
        self,
        eval_dataset,
        num_samples: int = 100
    ) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            eval_dataset: 评估数据集
            num_samples: 采样数量
        
        Returns:
            评估指标
        """
        self.model.eval()
        
        # 采样
        if len(eval_dataset) > num_samples:
            indices = random.sample(range(len(eval_dataset)), num_samples)
            samples = [eval_dataset[i] for i in indices]
        else:
            samples = list(eval_dataset)
        
        prompts = [s['prompt'] for s in samples]
        references = [s.get('reference', s.get('answer', '')) for s in samples]
        
        # 生成responses
        responses, _ = self.generate_responses(prompts, num_generations=1)
        
        # 计算奖励
        rewards = []
        format_correct = 0
        accuracy_correct = 0
        
        for response, reference in zip(responses, references):
            reward_result = self.reward_fn.compute(
                response, reference, return_details=True
            )
            rewards.append(reward_result.total_reward)
            
            if reward_result.format_reward > 0.5:
                format_correct += 1
            if reward_result.accuracy_reward > 0.5:
                accuracy_correct += 1
        
        metrics = {
            'eval_reward': np.mean(rewards),
            'eval_reward_std': np.std(rewards),
            'eval_format_accuracy': format_correct / len(responses),
            'eval_answer_accuracy': accuracy_correct / len(responses),
        }
        
        self.model.train()
        
        return metrics
    
    def save_checkpoint(
        self,
        output_dir: str,
        episode: int,
        metrics: Dict[str, float]
    ):
        """保存检查点"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存模型
        model_path = os.path.join(output_dir, f"checkpoint-{episode}")
        self.model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)
        
        # 保存指标
        metrics_path = os.path.join(output_dir, f"metrics-{episode}.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Checkpoint saved to {model_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        self.model.from_pretrained(checkpoint_path)
        self.tokenizer.from_pretrained(checkpoint_path)
        logger.info(f"Checkpoint loaded from {checkpoint_path}")


class GRPODataset(Dataset):
    """GRPO训练数据集"""
    
    def __init__(
        self,
        data_path: str,
        tokenizer,
        config,
        max_length: int = 4096
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.max_length = max_length
        
        # 加载数据
        if os.path.exists(data_path):
            with open(data_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
        else:
            logger.warning(f"Data file not found: {data_path}")
            self.data = []
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        
        return {
            'prompt': item.get('prompt', item.get('question', '')),
            'reference': item.get('reference', item.get('answer', '')),
            'metadata': item.get('metadata', {})
        }
    
    def collate_fn(self, batch: List[Dict[str, Any]]) -> GRPOBatch:
        """批次整理"""
        prompts = [item['prompt'] for item in batch]
        
        # 编码prompts
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_length_grpo
        )
        
        return GRPOBatch(
            prompts=prompts,
            prompt_ids=encoded.input_ids,
            prompt_mask=encoded.attention_mask
        )


def create_grpo_trainer(
    model,
    tokenizer,
    config,
    device: str = "cuda"
) -> GRPOTrainer:
    """创建GRPO训练器"""
    reward_fn = create_reward_function(config)
    
    return GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        reward_fn=reward_fn,
        device=device
    )
