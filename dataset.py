"""
Dataset Processing - GRPO Model Alignment
基于GRPO算法的大模型对齐 - 数据集处理
"""
import os
import json
import random
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import Dataset
import numpy as np


logger = logging.getLogger(__name__)


class BaseDataset(Dataset):
    """数据集基类"""
    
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
        self.data = []
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path: str):
        """加载数据"""
        if not os.path.exists(data_path):
            logger.warning(f"Data file not found: {data_path}")
            self.data = []
            return
        
        # 支持JSON和JSONL格式
        if data_path.endswith('.jsonl'):
            self.data = self._load_jsonl(data_path)
        else:
            self.data = self._load_json(data_path)
        
        logger.info(f"Loaded {len(self.data)} samples from {data_path}")
    
    def _load_json(self, path: str) -> List[Dict]:
        """加载JSON文件"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            # 如果是包含数据的字典
            if 'data' in data:
                return data['data']
            elif 'samples' in data:
                return data['samples']
            elif 'instances' in data:
                return data['instances']
        
        return []
    
    def _load_jsonl(self, path: str) -> List[Dict]:
        """加载JSONL文件"""
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        raise NotImplementedError


class SFTDataset(BaseDataset):
    """
    SFT数据集
    
    数据格式示例：
    {
        "prompt": "问题内容",
        "response": "完整回答（包含推理过程）",
        "thinking": "推理过程（可选）",
        "answer": "最终答案（可选）",
        "system": "系统提示（可选）"
    }
    """
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        
        prompt = item.get('prompt', item.get('question', ''))
        response = item.get('response', '')
        thinking = item.get('thinking', item.get('reasoning', ''))
        answer = item.get('answer', '')
        system = item.get('system', self.config.data.system_prompt)
        
        # 构建完整对话
        if thinking and answer:
            # 使用思维链格式
            response = (
                f"<|im_start|>think\n{thinking}<|im_end|>\n"
                f"<|im_start|>answer\n{answer}<|im_end|>"
            )
        
        # 格式化
        full_text = self._format_conversation(
            system=system,
            prompt=prompt,
            response=response
        )
        
        return {
            'text': full_text,
            'prompt': prompt,
            'response': response,
            'metadata': item.get('metadata', {})
        }
    
    def _format_conversation(
        self,
        system: str,
        prompt: str,
        response: str
    ) -> str:
        """格式化对话"""
        if system:
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n{response}<|im_end|>"
            )
        else:
            return (
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n{response}<|im_end|>"
            )
    
    def collate_fn(self, batch: List[Dict]) -> Dict:
        """批次整理"""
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
        # assistant部分计算损失，system和user部分不计算
        labels = input_ids.clone()
        
        for i, text in enumerate(texts):
            # 找到assistant开始位置
            assistant_token = "<|im_start|>assistant"
            pos = text.find(assistant_token)
            
            if pos != -1:
                # 找到assistant token的结束位置
                assistant_start = text[pos:].find("\n") + pos + 1
                
                # 编码assistant之前的内容
                prefix = text[:assistant_start]
                prefix_tokens = len(
                    self.tokenizer.encode(prefix, add_special_tokens=False)
                )
                
                # 设置labels
                labels[i, :prefix_tokens] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


class CoTDataset(SFTDataset):
    """
    思维链数据集
    
    专门处理包含详细推理过程的思维链数据
    """
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        
        prompt = item.get('prompt', item.get('question', ''))
        thinking = item.get('thinking', item.get('reasoning', ''))
        answer = item.get('answer', item.get('final_answer', ''))
        system = item.get('system', self.config.data.system_prompt)
        
        # 构建思维链格式
        response = (
            f"<|im_start|>think\n{thinking}<|im_end|>\n"
            f"<|im_start|>answer\n{answer}<|im_end|>"
        )
        
        full_text = self._format_conversation(
            system=system,
            prompt=prompt,
            response=response
        )
        
        return {
            'text': full_text,
            'prompt': prompt,
            'thinking': thinking,
            'answer': answer,
            'metadata': item.get('metadata', {})
        }


class GRPODataset(BaseDataset):
    """
    GRPO数据集
    
    数据格式：
    {
        "prompt": "问题",
        "reference": "参考答案",
        "answer": "答案（可选）",
        "metadata": {}
    }
    """
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        
        prompt = item.get('prompt', item.get('question', ''))
        reference = item.get('reference', item.get('answer', ''))
        
        return {
            'prompt': prompt,
            'reference': reference,
            'metadata': item.get('metadata', {})
        }
    
    def collate_fn(self, batch: List[Dict]) -> Dict:
        """批次整理"""
        prompts = [item['prompt'] for item in batch]
        references = [item['reference'] for item in batch]
        
        # 编码prompts
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.data.max_prompt_length_grpo
        )
        
        return {
            'prompts': prompts,
            'references': references,
            'prompt_ids': encoded.input_ids,
            'prompt_mask': encoded.attention_mask
        }


class MixedDataset(Dataset):
    """
    混合数据集
    
    支持多种数据源混合训练
    """
    
    def __init__(
        self,
        datasets: List[Dataset],
        weights: Optional[List[float]] = None
    ):
        self.datasets = datasets
        self.weights = weights or [1.0] * len(datasets)
        
        # 归一化权重
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
        
        # 计算总长度
        self.total_length = sum(len(d) for d in datasets)
        
        # 创建索引映射
        self._build_index()
    
    def _build_index(self):
        """构建索引映射"""
        self.index_map = []
        
        for dataset_idx, dataset in enumerate(self.datasets):
            for item_idx in range(len(dataset)):
                self.index_map.append((dataset_idx, item_idx))
        
        random.shuffle(self.index_map)
    
    def __len__(self):
        return self.total_length
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        dataset_idx, item_idx = self.index_map[idx]
        return self.datasets[dataset_idx][item_idx]


class DataProcessor:
    """
    数据处理器
    
    负责数据的清洗、过滤和增强
    """
    
    def __init__(self, config):
        self.config = config
    
    def process_sft_data(
        self,
        raw_data: List[Dict],
        min_length: int = 10,
        max_length: int = 8192,
        filter_duplicates: bool = True
    ) -> List[Dict]:
        """
        处理SFT数据
        
        Args:
            raw_data: 原始数据
            min_length: 最小长度
            max_length: 最大长度
            filter_duplicates: 是否过滤重复
        
        Returns:
            处理后的数据
        """
        processed = []
        seen = set()
        
        for item in raw_data:
            # 提取必要字段
            text = item.get('prompt', '') + item.get('response', '')
            
            # 长度过滤
            if len(text) < min_length or len(text) > max_length:
                continue
            
            # 重复过滤
            if filter_duplicates:
                text_hash = hash(text)
                if text_hash in seen:
                    continue
                seen.add(text_hash)
            
            processed.append(item)
        
        logger.info(
            f"Processed {len(processed)}/{len(raw_data)} samples "
            f"({len(processed)/len(raw_data)*100:.1f}%)"
        )
        
        return processed
    
    def process_grpo_data(
        self,
        raw_data: List[Dict],
        require_reference: bool = True
    ) -> List[Dict]:
        """
        处理GRPO数据
        
        Args:
            raw_data: 原始数据
            require_reference: 是否要求有参考答案
        
        Returns:
            处理后的数据
        """
        processed = []
        
        for item in raw_data:
            # 检查必要字段
            if not item.get('prompt'):
                continue
            
            if require_reference and not item.get('reference'):
                continue
            
            processed.append(item)
        
        logger.info(
            f"Processed {len(processed)}/{len(raw_data)} GRPO samples"
        )
        
        return processed
    
    def augment_with_fewshot(
        self,
        data: List[Dict],
        num_shots: int = 3,
        separator: str = "\n\n"
    ) -> List[Dict]:
        """
        使用few-shot增强数据
        
        Args:
            data: 原始数据
            num_shots: few-shot数量
            separator: 分隔符
        
        Returns:
            增强后的数据
        """
        # 选择示例
        examples = random.sample(data, min(num_shots, len(data)))
        
        # 构建few-shot prompt
        example_texts = []
        for ex in examples:
            prompt = ex.get('prompt', '')
            answer = ex.get('reference', ex.get('answer', ''))
            example_texts.append(f"Q: {prompt}\nA: {answer}")
        
        few_shot_prefix = separator.join(example_texts) + separator
        
        # 添加到数据
        augmented = []
        for item in data:
            new_item = item.copy()
            new_item['prompt'] = few_shot_prefix + "Q: " + item.get('prompt', '')
            augmented.append(new_item)
        
        return augmented
    
    def split_train_val(
        self,
        data: List[Dict],
        val_ratio: float = 0.1,
        seed: int = 42
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        划分训练集和验证集
        
        Args:
            data: 全部数据
            val_ratio: 验证集比例
            seed: 随机种子
        
        Returns:
            (训练集, 验证集)
        """
        random.seed(seed)
        random.shuffle(data)
        
        val_size = int(len(data) * val_ratio)
        
        return data[val_size:], data[:val_size]
    
    def save_data(
        self,
        data: List[Dict],
        output_path: str,
        format: str = 'json'
    ):
        """
        保存数据
        
        Args:
            data: 数据
            output_path: 输出路径
            format: 格式 (json/jsonl)
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if format == 'jsonl':
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
        else:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(data)} samples to {output_path}")


def create_dataset(
    data_path: str,
    dataset_type: str,
    tokenizer,
    config,
    max_length: int = 4096
) -> Dataset:
    """
    创建数据集
    
    Args:
        data_path: 数据路径
        dataset_type: 数据集类型 (sft/grpo/cot)
        tokenizer: 分词器
        config: 配置
        max_length: 最大长度
    
    Returns:
        数据集实例
    """
    if dataset_type.lower() == 'sft':
        return SFTDataset(data_path, tokenizer, config, max_length)
    elif dataset_type.lower() == 'cot':
        return CoTDataset(data_path, tokenizer, config, max_length)
    elif dataset_type.lower() == 'grpo':
        return GRPODataset(data_path, tokenizer, config, max_length)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
