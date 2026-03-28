"""
Inference Script - GRPO Model Alignment
基于GRPO算法的大模型对齐 - 推理脚本
"""
import os
import json
import argparse
import logging
from typing import Optional, List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

from config import FullConfig


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InferenceEngine:
    """推理引擎"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        use_vllm: bool = False,
        tensor_parallel_size: int = 1
    ):
        self.device = device
        self.use_vllm = use_vllm
        
        if use_vllm:
            self._init_vllm(model_path, tensor_parallel_size)
        else:
            self._init_transformers(model_path)
    
    def _init_transformers(self, model_path: str):
        """使用Transformers加载"""
        logger.info(f"Loading model from {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True
        )
        
        self.model.eval()
        
        # 生成配置
        self.gen_config = GenerationConfig(
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
    
    def _init_vllm(self, model_path: str, tensor_parallel_size: int):
        """使用vLLM加载"""
        try:
            from vllm import LLM, SamplingParams
            self.vllm_sampling_params = SamplingParams
        except ImportError:
            logger.error("vLLM not installed. Please install with: pip install vllm")
            raise
        
        logger.info(f"Loading model with vLLM from {model_path}")
        
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=True,
            dtype='bfloat16'
        )
        
        self.tokenizer = self.llm.get_tokenizer()
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 50,
        stop: Optional[List[str]] = None
    ) -> str:
        """
        生成响应
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            max_new_tokens: 最大生成长度
            temperature: 温度
            top_p: nucleus采样概率
            top_k: top-k采样
            stop: 停止词
        
        Returns:
            生成的响应
        """
        # 构建完整prompt
        if system_prompt:
            full_prompt = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        else:
            full_prompt = (
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        
        if self.use_vllm:
            return self._generate_vllm(
                full_prompt,
                max_new_tokens,
                temperature,
                top_p,
                top_k,
                stop
            )
        else:
            return self._generate_transformers(
                full_prompt,
                max_new_tokens,
                temperature,
                top_p,
                top_k,
                stop
            )
    
    def _generate_transformers(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop: Optional[List[str]]
    ) -> str:
        """Transformers生成"""
        # 编码
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        ).to(self.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                generation_config=self.gen_config
            )
        
        # 解码
        prompt_len = inputs.input_ids.shape[1]
        response_ids = outputs[0][prompt_len:]
        response = self.tokenizer.decode(
            response_ids,
            skip_special_tokens=False
        )
        
        # 移除停止词
        if stop:
            for s in stop:
                if s in response:
                    response = response.split(s)[0]
        
        return response
    
    def _generate_vllm(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop: Optional[List[str]]
    ) -> str:
        """vLLM生成"""
        sampling_params = self.vllm_sampling_params(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_new_tokens,
            stop=stop or [],
            stop_token_ids=[self.tokenizer.eos_token_id]
        )
        
        outputs = self.llm.generate([prompt], sampling_params)
        
        return outputs[0].outputs[0].text
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> str:
        """
        对话模式
        
        messages格式:
        [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ]
        """
        # 构建prompt
        prompt = ""
        for msg in messages:
            role = msg['role']
            content = msg['content']
            
            if role == "system":
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        
        # 添加assistant开始标记
        prompt += "<|im_start|>assistant\n"
        
        # 生成
        return self.generate(prompt=prompt, **kwargs)


def interactive_mode(model_path: str, use_vllm: bool = False):
    """交互模式"""
    engine = InferenceEngine(model_path, use_vllm=use_vllm)
    
    print("=" * 50)
    print("GRPO Model Inference")
    print("Type 'exit' to quit")
    print("=" * 50)
    
    system_prompt = input("System prompt (optional, press Enter to skip): ").strip()
    system_prompt = system_prompt if system_prompt else None
    
    while True:
        print("\n" + "=" * 50)
        user_input = input("User: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'q']:
            break
        
        if not user_input:
            continue
        
        print("\nAssistant: ", end="", flush=True)
        
        response = engine.generate(
            prompt=user_input,
            system_prompt=system_prompt,
            temperature=0.7,
            max_new_tokens=2048
        )
        
        print(response)
    
    print("\nGoodbye!")


def batch_inference(
    model_path: str,
    input_file: str,
    output_file: str,
    use_vllm: bool = False
):
    """批量推理"""
    # 加载数据
    with open(input_file, 'r', encoding='utf-8') as f:
        if input_file.endswith('.jsonl'):
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)
    
    # 创建引擎
    engine = InferenceEngine(model_path, use_vllm=use_vllm)
    
    # 推理
    results = []
    for item in data:
        prompt = item.get('prompt', item.get('question', ''))
        
        response = engine.generate(
            prompt=prompt,
            system_prompt=item.get('system'),
            temperature=item.get('temperature', 0.7),
            max_new_tokens=item.get('max_tokens', 2048)
        )
        
        results.append({
            'prompt': prompt,
            'response': response,
            'reference': item.get('reference', item.get('answer', ''))
        })
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="GRPO Model Inference")
    
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to trained model'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['interactive', 'batch'],
        default='interactive',
        help='Inference mode'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        help='Input file for batch mode'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='inference_results.json',
        help='Output file for batch mode'
    )
    
    parser.add_argument(
        '--use_vllm',
        action='store_true',
        help='Use vLLM for faster inference'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'interactive':
        interactive_mode(args.model_path, args.use_vllm)
    elif args.mode == 'batch':
        if not args.input:
            raise ValueError("--input required for batch mode")
        batch_inference(args.model_path, args.input, args.output, args.use_vllm)


if __name__ == '__main__':
    main()
