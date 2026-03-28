"""
SFT Trainer - Supervised Fine-Tuning
基于GRPO算法的大模型对齐 - SFT训练器
"""
import os
import json
import math
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm
import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class SFTBatch:
    """SFT训练批次"""
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class SFTTrainer:
    """
    SFT (Supervised Fine-Tuning) Trainer
    
    使用高质量的思维链数据进行监督微调
    让模型学习标准的推理格式
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        config,
        device: str = "cuda"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        
        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 学习率调度器
        total_steps = config.num_train_epochs * 1000  # 假设1000步/epoch
        warmup_steps = int(total_steps * config.warmup_ratio)
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=config.learning_rate * 0.1
        )
        
        # 统计
        self.global_step = 0
        self.best_loss = float('inf')
        
        # 训练状态
        self.is_training = False
        self.model.to(device)
    
    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算SFT损失
        
        使用CrossEntropyLoss，只计算response部分的损失
        prompt部分不参与损失计算
        
        Args:
            input_ids: 输入token ids
            attention_mask: attention mask
            labels: 标签
        
        Returns:
            (loss, metrics)
        """
        # 查找prompt结束位置
        # 假设labels中-100表示不参与损失计算的位置
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        logits = outputs.logits  # (batch, seq, vocab)
        
        # 计算损失
        # 将labels中-100的位置mask掉
        labels_masked = labels.clone()
        labels_masked[labels == -100] = 0
        
        # 计算交叉熵
        loss_fct = nn.CrossEntropyLoss(
            ignore_index=-100,
            label_smoothing=self.config.label_smoothing
        )
        
        # 调整形状
        loss = loss_fct(
            logits.view(-1, logits.size(-1)),
            labels.view(-1)
        )
        
        # 计算准确率
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            # 只计算非mask位置
            mask = (labels != -100)
            correct = (preds == labels) & mask
            accuracy = correct.sum().item() / mask.sum().item() if mask.sum() > 0 else 0
        
        metrics = {
            'loss': loss.item(),
            'accuracy': accuracy,
            'lr': self.optimizer.param_groups[0]['lr']
        }
        
        return loss, metrics
    
    def train_step(
        self,
        batch: SFTBatch
    ) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            batch: 训练批次
        
        Returns:
            训练指标
        """
        self.model.train()
        
        # 前向传播
        loss, metrics = self.compute_loss(
            batch.input_ids,
            batch.attention_mask,
            batch.labels
        )
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm
            )
        
        # 更新参数
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        
        self.global_step += 1
        
        return metrics
    
    def evaluate(
        self,
        eval_dataset
    ) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            eval_dataset: 评估数据集
        
        Returns:
            评估指标
        """
        self.model.eval()
        
        total_loss = 0
        total_accuracy = 0
        num_batches = 0
        
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=self.config.per_device_train_batch_size,
            shuffle=False,
            collate_fn=lambda b: self._collate(b, is_train=False)
        )
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating"):
                loss, metrics = self.compute_loss(
                    batch.input_ids.to(self.device),
                    batch.attention_mask.to(self.device),
                    batch.labels.to(self.device)
                )
                
                total_loss += metrics['loss']
                total_accuracy += metrics['accuracy']
                num_batches += 1
        
        metrics = {
            'eval_loss': total_loss / num_batches,
            'eval_accuracy': total_accuracy / num_batches
        }
        
        self.model.train()
        
        return metrics
    
    def _collate(self, batch: List[Dict], is_train: bool = True) -> SFTBatch:
        """批次整理"""
        raise NotImplementedError("Use SFTDataset.collate_fn instead")
    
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
        
        # 保存优化器
        optimizer_path = os.path.join(output_dir, f"optimizer-{episode}.pt")
        torch.save({
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step
        }, optimizer_path)
        
        # 保存指标
        metrics_path = os.path.join(output_dir, f"metrics-{episode}.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Checkpoint saved to {model_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        self.model.from_pretrained(checkpoint_path)
        
        optimizer_path = checkpoint_path.replace('checkpoint', 'optimizer').replace('model', 'optimizer')
        if os.path.exists(optimizer_path):
            checkpoint = torch.load(optimizer_path)
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.global_step = checkpoint['global_step']
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")


class SFTDataset(Dataset):
    """
    SFT训练数据集
    
    格式要求（JSONL或JSON）：
    {
        "prompt": "用户问题",
        "response": "模型响应（包含think和answer标签）",
        "system": "系统提示（可选）",
        "reasoning": "推理过程（可选）",
        "answer": "最终答案（可选）"
    }
    """
    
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
        self.data = self._load_data(data_path)
        
        logger.info(f"Loaded {len(self.data)} samples from {data_path}")
    
    def _load_data(self, data_path: str) -> List[Dict]:
        """加载数据"""
        if not os.path.exists(data_path):
            logger.warning(f"Data file not found: {data_path}")
            return []
        
        if data_path.endswith('.jsonl'):
            data = []
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        else:
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        
        prompt = item.get('prompt', item.get('question', ''))
        response = item.get('response', item.get('answer', ''))
        system = item.get('system', self.config.data.system_prompt)
        
        # 构建完整对话
        if system:
            full_text = f"{system}\n\nUser: {prompt}\n\nAssistant: {response}"
        else:
            full_text = f"User: {prompt}\n\nAssistant: {response}"
        
        return {
            'text': full_text,
            'prompt': prompt,
            'response': response,
            'metadata': item.get('metadata', {})
        }
    
    def collate_fn(self, batch: List[Dict[str, Any]]) -> SFTBatch:
        """
        批次整理
        
        格式化为：
        <|im_start|>system
        {system_prompt}<|im_end|>
        <|im_start|>user
        {prompt}<|im_end|>
        <|im_start|>think
        {thinking}<|im_end|>
        <|im_start|>answer
        {answer}<|im_end|>
        
        其中：
        - system和user部分作为prompt，不参与损失计算
        - think和answer部分作为response，参与损失计算
        """
        texts = [item['text'] for item in batch]
        
        # 编码
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False
        )
        
        input_ids = encoded.input_ids
        attention_mask = encoded.attention_mask
        
        # 创建labels
        # 使用-100标记不需要计算损失的位置
        labels = input_ids.clone()
        
        # 查找各个分隔符的位置
        for i in range(len(texts)):
            text = texts[i]
            
            # 找到assistant开始位置
            assistant_token = "<|im_start|>assistant"
            think_token = "<|im_start|>think"
            
            # 找到assistant响应开始
            assistant_pos = text.find(assistant_token)
            if assistant_pos == -1:
                # 如果没有assistant标记，尝试找user结束位置
                user_end = text.find("\n\n")
                if user_end != -1:
                    # user部分之后都是响应
                    assistant_pos = user_end + 2
            
            if assistant_pos != -1:
                # 找到assistant token结束位置
                assistant_end = text.find("\n", assistant_pos)
                if assistant_end == -1:
                    assistant_end = len(text)
                
                # 找到assistant token在编码后的位置
                # 将assistant之前的部分设置为-100
                assistant_prefix = text[:assistant_end]
                tokens = self.tokenizer.encode(
                    assistant_prefix,
                    add_special_tokens=True
                )
                
                # 设置labels
                for j in range(len(tokens)):
                    if j < labels.shape[1]:
                        labels[i, j] = -100
        
        return SFTBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )


class CoTDataset(SFTDataset):
    """
    思维链数据集
    
    专门处理包含推理过程的思维链数据
    """
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        
        prompt = item.get('prompt', item.get('question', ''))
        thinking = item.get('thinking', item.get('reasoning', ''))
        answer = item.get('answer', item.get('response', ''))
        system = item.get('system', self.config.data.system_prompt)
        
        # 构建带思维链的响应
        # 格式: <|im_start|>think\n{thinking}<|im_end|>\n<|im_start|>answer\n{answer}<|im_end|>
        response = f"<|im_start|>think\n{thinking}<|im_end|>\n<|im_start|>answer\n{answer}<|im_end|>"
        
        # 构建完整文本
        if system:
            full_text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n{response}"
        else:
            full_text = f"<|im_start|>user\n{prompt}<|im_end|>\n{response}"
        
        return {
            'text': full_text,
            'prompt': prompt,
            'thinking': thinking,
            'answer': answer,
            'metadata': item.get('metadata', {})
        }


def create_sft_trainer(
    model,
    tokenizer,
    config,
    device: str = "cuda"
) -> SFTTrainer:
    """创建SFT训练器"""
    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device
    )
