"""
GRPO Model Alignment Configuration
基于GRPO算法的大模型对齐配置
"""
from dataclasses import dataclass, field
from typing import Optional, List
import torch


@dataclass
class ModelConfig:
    """模型配置"""
    model_name: str = "Qwen/Qwen3-1.7B-Base"
    model_path: Optional[str] = None
    trust_remote_code: bool = True
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    
    # LoRA配置
    use_lora: bool = True
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


@dataclass
class DataConfig:
    """数据配置"""
    # 原始数据
    sft_data_path: str = "./data/sft_train.json"
    sft_val_data_path: str = "./data/sft_val.json"
    grpo_data_path: str = "./data/grpo_train.json"
    
    # 格式化配置
    system_prompt: str = "You are a helpful AI assistant with strong reasoning abilities."
    think_start_tag: str = "<|im_start|>think"
    think_end_tag: str = "<|im_end|>"
    answer_start_tag: str = "<|im_start|>answer"
    answer_end_tag: str = "<|im_end|>"
    
    # SFT数据处理
    max_sft_length: int = 4096
    max_prompt_length: int = 1024
    max_response_length: int = 3072
    
    # GRPO数据处理
    max_grpo_length: int = 8192
    max_prompt_length_grpo: int = 1024
    max_response_length_grpo: int = 7168


@dataclass
class GRPOConfig:
    """GRPO训练配置"""
    # 基础参数
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_grad_norm: float = 1.0
    
    # GRPO特有参数
    num_generations: int = 4  # 每个prompt生成多个response
    grpo_beta: float = 0.04  # KL散度系数
    grpo_eps: float = 0.2  # clip范围
    advantage_norm: bool = True  # 是否归一化优势函数
    advantages_aggregation: str = "mean"  # 组内聚合方式: mean/rm_std
    
    # 奖励权重
    reward_accuracy_weight: float = 1.0
    reward_format_weight: float = 0.3
    reward_length_weight: float = -0.01
    reward_steps_weight: float = 0.1
    
    # 长度惩罚
    length_penalty_start: int = 1024  # 超过此长度开始惩罚
    length_penalty_scale: float = 0.02
    max_response_length_grpo: int = 7168
    
    # 推理配置
    generation_temperature: float = 0.7
    generation_top_p: float = 0.95
    generation_top_k: int = 50
    generation_max_tokens: int = 4096


@dataclass
class SFTConfig:
    """SFT训练配置"""
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.0


@dataclass
class SystemConfig:
    """系统配置"""
    output_dir: str = "./output"
    seed: int = 42
    bf16: bool = True
    tf32: bool = True
    gradient_checkpointing: bool = True
    use_compile: bool = False
    enable_fsdp: bool = False
    
    # 分布式训练
    deepspeed_config: Optional[str] = None
    
    # 推理加速
    use_vllm: bool = True
    vllm_tensor_parallel_size: int = 1
    
    # 日志
    report_to: str = "tensorboard"
    run_name: str = "grpo_alignment"


@dataclass
class FullConfig:
    """完整配置"""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    
    @classmethod
    def from_dict(cls, config_dict):
        """从字典加载配置"""
        def _dict_to_obj(d):
            if isinstance(d, dict):
                for key, value in d.items():
                    d[key] = _dict_to_obj(value)
                return type('Config', (), d)()
            return d
        return _dict_to_obj(config_dict)
    
    def save(self, path: str):
        """保存配置到文件"""
        import json
        config_dict = {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'sft': self.sft.__dict__,
            'grpo': self.grpo.__dict__,
            'system': self.system.__dict__
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str):
        """从文件加载配置"""
        import json
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        model = ModelConfig(**config_dict.get('model', {}))
        data = DataConfig(**config_dict.get('data', {}))
        sft = SFTConfig(**config_dict.get('sft', {}))
        grpo = GRPOConfig(**config_dict.get('grpo', {}))
        system = SystemConfig(**config_dict.get('system', {}))
        
        return cls(model=model, data=data, sft=sft, grpo=grpo, system=system)


def get_default_config() -> FullConfig:
    """获取默认配置"""
    return FullConfig()
