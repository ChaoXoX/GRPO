"""
Utility Functions - GRPO Model Alignment
基于GRPO算法的大模型对齐 - 工具函数
"""
import os
import json
import random
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist


logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # PyTorch确定性设置
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> str:
    """获取设备"""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def count_parameters(model) -> int:
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model) -> int:
    """统计可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model) -> float:
    """获取模型大小（MB）"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    return (param_size + buffer_size) / 1024 / 1024


def setup_distributed():
    """初始化分布式训练"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank
        )
        
        return True
    
    return False


def cleanup_distributed():
    """清理分布式训练"""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """是否主进程"""
    return not dist.is_initialized() or dist.get_rank() == 0


def synchronize():
    """同步所有进程"""
    if dist.is_initialized():
        dist.barrier()


def gather_tensors(tensor: torch.Tensor) -> List[torch.Tensor]:
    """收集所有进程的tensor"""
    if not dist.is_initialized():
        return [tensor]
    
    world_size = dist.get_world_size()
    
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor)
    
    return tensor_list


def reduce_tensor(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """归约tensor"""
    if not dist.is_initialized():
        return tensor
    
    rt = tensor.clone()
    dist.all_reduce(rt, op=op)
    
    return rt


def average_gradients(model):
    """平均梯度（分布式训练）"""
    if not dist.is_initialized():
        return
    
    world_size = dist.get_world_size()
    
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= world_size


class AverageMeter:
    """平均值计量器"""
    
    def __init__(self, name: str = ''):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        return f'{self.name}: {self.avg:.4f}'


class Timer:
    """计时器"""
    
    def __init__(self):
        self.start_time = None
        self.elapsed = 0
    
    def start(self):
        import time
        self.start_time = time.time()
    
    def stop(self):
        import time
        if self.start_time:
            self.elapsed = time.time() - self.start_time
            self.start_time = None
        return self.elapsed
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


def save_json(data: Any, path: str, indent: int = 2):
    """保存JSON"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: str) -> Any:
    """加载JSON"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """查找最新的检查点"""
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None
    
    checkpoints = list(checkpoint_dir.glob('checkpoint-*'))
    
    if not checkpoints:
        return None
    
    # 按epoch number排序
    checkpoints.sort(
        key=lambda p: int(p.name.split('-')[-1]),
        reverse=True
    )
    
    return str(checkpoints[0])


def format_time(seconds: float) -> str:
    """格式化时间"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def get_gpu_memory():
    """获取GPU显存使用"""
    if not torch.cuda.is_available():
        return {}
    
    memory_info = {}
    
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024 / 1024 / 1024
        reserved = torch.cuda.memory_reserved(i) / 1024 / 1024 / 1024
        max_allocated = torch.cuda.max_memory_allocated(i) / 1024 / 1024 / 1024
        
        memory_info[f'gpu_{i}'] = {
            'allocated_gb': allocated,
            'reserved_gb': reserved,
            'max_allocated_gb': max_allocated
        }
    
    return memory_info


def print_gpu_memory():
    """打印GPU显存使用"""
    info = get_gpu_memory()
    
    for name, mem in info.items():
        logger.info(
            f"{name}: allocated={mem['allocated_gb']:.2f}GB, "
            f"reserved={mem['reserved_gb']:.2f}GB, "
            f"max={mem['max_allocated_gb']:.2f}GB"
        )


def cleanup_memory():
    """清理显存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class MemoryTracker:
    """显存追踪器"""
    
    def __init__(self):
        self.peak_memory = 0
        self.start_memory = 0
    
    def start(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self.start_memory = torch.cuda.memory_allocated() / 1024 / 1024
    
    def stop(self):
        if torch.cuda.is_available():
            self.peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    def get_peak_mb(self):
        return self.peak_memory
    
    def get_peak_gb(self):
        return self.peak_memory / 1024


def ensure_dir(path: str):
    """确保目录存在"""
    Path(path).mkdir(parents=True, exist_ok=True)


def list_files(directory: str, extension: str = None) -> List[str]:
    """列出目录中的文件"""
    path = Path(directory)
    
    if not path.exists():
        return []
    
    if extension:
        return [str(f) for f in path.glob(f'*.{extension}')]
    else:
        return [str(f) for f in path.iterdir() if f.is_file()]
