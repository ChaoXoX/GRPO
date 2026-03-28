"""
Main Training Script - GRPO Model Alignment
基于GRPO算法的大模型对齐 - 主训练脚本
"""
import os
import sys
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    set_seed,
    TrainerCallback,
    TrainingArguments,
    TrainerState,
    TrainerControl
)

# 导入项目模块
from config import FullConfig, get_default_config
from dataset import GRPODataset, SFTDataset, CoTDataset
from sft_trainer import SFTTrainer, create_sft_trainer
from grpo_trainer import GRPOTrainer, create_grpo_trainer


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('training.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="GRPO Model Alignment Training"
    )
    
    # 训练阶段
    parser.add_argument(
        '--stage',
        type=str,
        choices=['sft', 'grpo', 'both'],
        default='both',
        help='Training stage: sft, grpo, or both'
    )
    
    # 配置
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file'
    )
    
    # 模型
    parser.add_argument(
        '--model_name',
        type=str,
        default='Qwen/Qwen3-1.7B-Base',
        help='Model name or path'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='Local model path'
    )
    
    # 数据
    parser.add_argument(
        '--sft_data',
        type=str,
        default='./data/sft_train.json',
        help='SFT training data path'
    )
    
    parser.add_argument(
        '--sft_val_data',
        type=str,
        default='./data/sft_val.json',
        help='SFT validation data path'
    )
    
    parser.add_argument(
        '--grpo_data',
        type=str,
        default='./data/grpo_train.json',
        help='GRPO training data path'
    )
    
    # 输出
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./output',
        help='Output directory'
    )
    
    # 训练参数
    parser.add_argument(
        '--num_epochs',
        type=int,
        default=3,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=4,
        help='Batch size per device'
    )
    
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=1e-5,
        help='Learning rate'
    )
    
    # 其他
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume from checkpoint'
    )
    
    parser.add_argument(
        '--eval_only',
        action='store_true',
        help='Evaluation only'
    )
    
    return parser.parse_args()


def setup_model_and_tokenizer(config):
    """加载模型和分词器"""
    logger.info(f"Loading model: {config.model.model_name}")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name,
        trust_remote_code=config.model.trust_remote_code,
        padding_side='right'
    )
    
    # 设置pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 加载模型
    model_kwargs = {
        'trust_remote_code': config.model.trust_remote_code,
        'torch_dtype': torch.bfloat16 if config.system.bf16 else torch.float32,
        'device_map': 'auto'
    }
    
    if config.model.model_path:
        model = AutoModelForCausalLM.from_pretrained(
            config.model.model_path,
            **model_kwargs
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            config.model.model_name,
            **model_kwargs
        )
    
    # 配置梯度 checkpointing
    if config.system.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    logger.info(f"Model loaded successfully")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    
    return model, tokenizer


def setup_model_with_lora(model, config):
    """配置LoRA"""
    if not config.model.use_lora:
        return model
    
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        
        logger.info("Setting up LoRA...")
        
        lora_config = LoraConfig(
            r=config.model.lora_r,
            lora_alpha=config.model.lora_alpha,
            lora_dropout=config.model.lora_dropout,
            target_modules=config.model.target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        
        return model
    except ImportError:
        logger.warning("peft not installed, skipping LoRA")
        return model


def train_sft(config, model, tokenizer, output_dir):
    """训练SFT模型"""
    logger.info("=" * 50)
    logger.info("Starting SFT Training")
    logger.info("=" * 50)
    
    # 创建训练器
    trainer = create_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # 加载数据
    sft_train_dataset = SFTDataset(
        data_path=config.data.sft_data_path,
        tokenizer=tokenizer,
        config=config,
        max_length=config.data.max_sft_length
    )
    
    sft_val_dataset = None
    if os.path.exists(config.data.sft_val_data_path):
        sft_val_dataset = SFTDataset(
            data_path=config.data.sft_val_data_path,
            tokenizer=tokenizer,
            config=config,
            max_length=config.data.max_sft_length
        )
    
    # 训练
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        sft_train_dataset,
        batch_size=config.sft.per_device_train_batch_size,
        shuffle=True,
        collate_fn=sft_train_dataset.collate_fn,
        num_workers=2
    )
    
    for epoch in range(config.sft.num_train_epochs):
        logger.info(f"Epoch {epoch + 1}/{config.sft.num_train_epochs}")
        
        epoch_metrics = {'loss': 0, 'accuracy': 0}
        
        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            batch.input_ids = batch.input_ids.to(trainer.device)
            batch.attention_mask = batch.attention_mask.to(trainer.device)
            batch.labels = batch.labels.to(trainer.device)
            
            metrics = trainer.train_step(batch)
            
            epoch_metrics['loss'] += metrics['loss']
            epoch_metrics['accuracy'] += metrics['accuracy']
            
            if step % config.sft.logging_steps == 0:
                logger.info(
                    f"Step {step}: loss={metrics['loss']:.4f}, "
                    f"acc={metrics['accuracy']:.4f}, lr={metrics['lr']:.2e}"
                )
        
        # 评估
        if sft_val_dataset:
            eval_metrics = trainer.evaluate(sft_val_dataset)
            logger.info(f"Validation: {eval_metrics}")
        
        # 保存检查点
        trainer.save_checkpoint(
            output_dir=output_dir,
            episode=epoch + 1,
            metrics=epoch_metrics
        )
    
    logger.info("SFT Training completed")
    
    return model, tokenizer


def train_grpo(config, model, tokenizer, output_dir):
    """训练GRPO模型"""
    logger.info("=" * 50)
    logger.info("Starting GRPO Training")
    logger.info("=" * 50)
    
    # 创建训练器
    trainer = create_grpo_trainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # 加载数据
    grpo_dataset = GRPODataset(
        data_path=config.data.grpo_data_path,
        tokenizer=tokenizer,
        config=config,
        max_length=config.data.max_grpo_length
    )
    
    # 训练
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        grpo_dataset,
        batch_size=config.grpo.per_device_train_batch_size,
        shuffle=True,
        collate_fn=grpo_dataset.collate_fn,
        num_workers=2
    )
    
    for epoch in range(config.grpo.num_train_epochs):
        logger.info(f"Epoch {epoch + 1}/{config.grpo.num_train_epochs}")
        
        epoch_metrics = {
            'reward': 0,
            'policy_loss': 0,
            'kl': 0
        }
        
        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            batch.prompt_ids = batch.prompt_ids.to(trainer.device)
            batch.prompt_mask = batch.prompt_mask.to(trainer.device)
            
            # 生成responses并计算奖励
            prompts = batch.prompts
            
            # 这里需要从数据集中获取reference
            # 实际实现中需要处理
            batch.responses, batch.rewards = trainer.generate_responses(prompts)
            batch.advantages = trainer.compute_advantages(
                batch.rewards,
                config.grpo.num_generations
            )
            
            # 训练步骤
            metrics = trainer.train_step(batch)
            
            epoch_metrics['reward'] += metrics.get('reward_mean', 0)
            epoch_metrics['policy_loss'] += metrics.get('policy_loss', 0)
            epoch_metrics['kl'] += metrics.get('kl', 0)
            
            if step % config.grpo.logging_steps == 0:
                logger.info(
                    f"Step {step}: reward={metrics.get('reward_mean', 0):.4f}, "
                    f"policy_loss={metrics.get('policy_loss', 0):.4f}, "
                    f"kl={metrics.get('kl', 0):.4f}"
                )
        
        # 保存检查点
        trainer.save_checkpoint(
            output_dir=output_dir,
            episode=epoch + 1,
            metrics=epoch_metrics
        )
    
    logger.info("GRPO Training completed")
    
    return model, tokenizer


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载配置
    if args.config:
        config = FullConfig.load(args.config)
    else:
        config = get_default_config()
        config.model.model_name = args.model_name
        config.model.model_path = args.model_path
        config.data.sft_data_path = args.sft_data
        config.data.sft_val_data_path = args.sft_val_data
        config.data.grpo_data_path = args.grpo_data
        config.system.output_dir = args.output_dir
    
    # 保存配置
    config.save(output_dir / 'config.json')
    
    # 加载模型和分词器
    model, tokenizer = setup_model_and_tokenizer(config)
    
    # 配置LoRA
    model = setup_model_with_lora(model, config)
    
    # 根据阶段训练
    if args.stage in ['sft', 'both']:
        # SFT阶段
        sft_output_dir = output_dir / 'sft'
        sft_output_dir.mkdir(exist_ok=True)
        model, tokenizer = train_sft(config, model, tokenizer, str(sft_output_dir))
    
    if args.stage in ['grpo', 'both']:
        # GRPO阶段
        grpo_output_dir = output_dir / 'grpo'
        grpo_output_dir.mkdir(exist_ok=True)
        
        # 重新加载模型（如果是both，需要从SFT检查点加载）
        if args.stage == 'both':
            sft_checkpoint = output_dir / 'sft'
            checkpoints = list(sft_checkpoint.glob('checkpoint-*'))
            if checkpoints:
                latest_checkpoint = max(checkpoints, key=lambda p: int(p.name.split('-')[-1]))
                logger.info(f"Loading SFT checkpoint: {latest_checkpoint}")
                model, tokenizer = setup_model_and_tokenizer(config)
                model = setup_model_with_lora(model, config)
                model.from_pretrained(str(latest_checkpoint))
        
        model, tokenizer = train_grpo(config, model, tokenizer, str(grpo_output_dir))
    
    logger.info("All training completed!")
    
    # 保存最终模型
    final_path = output_dir / 'final'
    model.save_pretrained(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    logger.info(f"Final model saved to {final_path}")


if __name__ == '__main__':
    main()
