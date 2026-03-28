"""
Evaluation Script - GRPO Model Alignment
基于GRPO算法的大模型对齐 - 评估脚本
"""
import os
import json
import argparse
import logging
from typing import Dict, List, Optional
from tqdm import tqdm
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import FullConfig, get_default_config
from reward import CompositeReward, create_reward_function


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Evaluator:
    """模型评估器"""
    
    def __init__(
        self,
        model,
        tokenizer,
        config,
        reward_fn: Optional[CompositeReward] = None
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.reward_fn = reward_fn or create_reward_function(config)
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.95
    ) -> str:
        """生成响应"""
        # 编码
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.data.max_prompt_length_grpo
        ).to(self.model.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # 解码
        prompt_len = inputs.input_ids.shape[1]
        response_ids = outputs[0][prompt_len:]
        response = self.tokenizer.decode(
            response_ids,
            skip_special_tokens=False
        )
        
        return response
    
    def evaluate_sample(
        self,
        prompt: str,
        reference: str
    ) -> Dict:
        """评估单个样本"""
        # 生成响应
        response = self.generate(prompt)
        
        # 计算奖励
        reward_result = self.reward_fn.compute(
            response, reference, return_details=True
        )
        
        return {
            'prompt': prompt,
            'reference': reference,
            'response': response,
            'total_reward': reward_result.total_reward,
            'accuracy_reward': reward_result.accuracy_reward,
            'format_reward': reward_result.format_reward,
            'length_reward': reward_result.length_reward,
            'steps_reward': reward_result.steps_reward
        }
    
    def evaluate_dataset(
        self,
        data_path: str,
        num_samples: Optional[int] = None,
        output_path: Optional[str] = None
    ) -> Dict:
        """评估数据集"""
        # 加载数据
        if data_path.endswith('.jsonl'):
            with open(data_path, 'r', encoding='utf-8') as f:
                data = [json.loads(line) for line in f]
        else:
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        
        # 采样
        if num_samples and num_samples < len(data):
            import random
            data = random.sample(data, num_samples)
        
        # 评估
        results = []
        for item in tqdm(data, desc="Evaluating"):
            prompt = item.get('prompt', item.get('question', ''))
            reference = item.get('reference', item.get('answer', ''))
            
            result = self.evaluate_sample(prompt, reference)
            results.append(result)
        
        # 统计
        metrics = self._compute_metrics(results)
        
        # 保存
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'metrics': metrics,
                    'samples': results
                }, f, indent=2, ensure_ascii=False)
        
        return metrics
    
    def _compute_metrics(self, results: List[Dict]) -> Dict:
        """计算评估指标"""
        total = len(results)
        
        accuracy_count = sum(1 for r in results if r['accuracy_reward'] > 0.5)
        format_count = sum(1 for r in results if r['format_reward'] > 0.5)
        
        avg_reward = np.mean([r['total_reward'] for r in results])
        avg_accuracy = np.mean([r['accuracy_reward'] for r in results])
        avg_format = np.mean([r['format_reward'] for r in results])
        
        return {
            'num_samples': total,
            'accuracy_rate': accuracy_count / total if total > 0 else 0,
            'format_rate': format_count / total if total > 0 else 0,
            'avg_total_reward': avg_reward,
            'avg_accuracy_reward': avg_accuracy,
            'avg_format_reward': avg_format
        }


def evaluate_benchmarks(
    model_path: str,
    output_dir: str,
    benchmark_datasets: Dict[str, str] = None
):
    """评估多个基准数据集"""
    if benchmark_datasets is None:
        benchmark_datasets = {
            'gsm8k': './data/benchmarks/gsm8k_test.json',
            'math': './data/benchmarks/math_test.json',
            'mmlu': './data/benchmarks/mmlu_test.json'
        }
    
    # 加载模型
    logger.info(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        trust_remote_code=True
    )
    
    # 创建评估器
    config = get_default_config()
    evaluator = Evaluator(model, tokenizer, config)
    
    # 评估各数据集
    results = {}
    for name, path in benchmark_datasets.items():
        if not os.path.exists(path):
            logger.warning(f"Benchmark not found: {path}")
            continue
        
        logger.info(f"Evaluating {name}...")
        output_path = os.path.join(output_dir, f'{name}_results.json')
        
        metrics = evaluator.evaluate_dataset(
            path,
            output_path=output_path
        )
        
        results[name] = metrics
        logger.info(f"{name}: {metrics}")
    
    # 保存汇总结果
    summary_path = os.path.join(output_dir, 'benchmark_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output', type=str, default='eval_results.json')
    parser.add_argument('--num_samples', type=int, default=None)
    args = parser.parse_args()
    
    # 加载模型
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        trust_remote_code=True
    )
    
    # 评估
    config = get_default_config()
    evaluator = Evaluator(model, tokenizer, config)
    
    metrics = evaluator.evaluate_dataset(
        args.data_path,
        num_samples=args.num_samples,
        output_path=args.output
    )
    
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
