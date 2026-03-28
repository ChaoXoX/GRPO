"""
GRPO Model Alignment - Reward Functions
基于GRPO算法的大模型对齐 - 奖励函数
"""
import re
import math
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass
class RewardResult:
    """奖励计算结果"""
    total_reward: float
    accuracy_reward: float = 0.0
    format_reward: float = 0.0
    length_reward: float = 0.0
    steps_reward: float = 0.0
    reward_details: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.reward_details is None:
            self.reward_details = {}


class BaseReward:
    """奖励基类"""
    
    def compute(self, response: str, reference: str, **kwargs) -> float:
        """
        计算奖励
        
        Args:
            response: 模型生成的响应
            reference: 参考答案
        
        Returns:
            奖励值
        """
        raise NotImplementedError


class AccuracyReward(BaseReward):
    """准确性奖励 - 通过规则匹配验证答案正确性"""
    
    def __init__(
        self,
        tolerance: float = 1e-6,
        use_partial_match: bool = True,
        numeric_tolerance: float = 0.01
    ):
        self.tolerance = tolerance
        self.use_partial_match = use_partial_match
        self.numeric_tolerance = numeric_tolerance
    
    def compute(self, response: str, reference: str, **kwargs) -> float:
        """
        计算准确性奖励
        
        Args:
            response: 模型生成的响应
            reference: 参考答案
        
        Returns:
            准确性奖励 (0.0 或 1.0)
        """
        # 提取答案
        extracted_answer = self._extract_answer(response)
        reference_answer = self._extract_answer(reference)
        
        if not extracted_answer or not reference_answer:
            return 0.0
        
        # 尝试数值匹配
        if self._is_numeric(extracted_answer) and self._is_numeric(reference_answer):
            try:
                resp_num = float(extracted_answer)
                ref_num = float(reference_answer)
                if abs(resp_num - ref_num) <= self.numeric_tolerance:
                    return 1.0
                return 0.0
            except (ValueError, TypeError):
                pass
        
        # 文本匹配
        if self.use_partial_match:
            similarity = self._text_similarity(extracted_answer, reference_answer)
            return 1.0 if similarity > 0.85 else 0.0
        else:
            return 1.0 if extracted_answer.strip() == reference_answer.strip() else 0.0
    
    def _extract_answer(self, text: str) -> str:
        """从文本中提取答案"""
        # 首先尝试提取<answer>标签中的内容
        answer_pattern = r'<\|im_start\|>answer\n?(.*?)(?:<\|im_end\|>|$)'
        match = re.search(answer_pattern, text, re.DOTALL)
        if match:
            answer = match.group(1).strip()
            # 移除推理过程，只保留最终答案
            lines = answer.split('\n')
            for line in reversed(lines):
                line = line.strip()
                if line and not line.startswith('='):
                    # 检查是否是答案行
                    if any(x in line.lower() for x in ['答案', 'result', 'answer', '所以', '因此']):
                        continue
                    return line
            return answer
        
        # 尝试提取"答案是"、"答案："后面的内容
        patterns = [
            r'答案是[：:\s]*(.+?)(?:\n|$)',
            r'答案[：:\s]*(.+?)(?:\n|$)',
            r'所以[，,](.+?)(?:\n|$)',
            r'因此[，,](.+?)(?:\n|$)',
            r'answer[：:\s]*(.+?)(?:\n|$)',
            r'result[：:\s]*(.+?)(?:\n|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # 返回最后一行
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        if lines:
            return lines[-1]
        
        return text.strip()
    
    def _is_numeric(self, text: str) -> bool:
        """判断文本是否为数值"""
        text = text.replace(',', '').replace('.', '').replace('-', '').replace('+', '')
        return text.replace(' ', '').isdigit() or text.replace(' ', '').replace('e', '').replace('E', '').isdigit()
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度"""
        return SequenceMatcher(None, text1, text2).ratio()


class FormatReward(BaseReward):
    """格式奖励 - 验证响应格式是否符合要求"""
    
    def __init__(
        self,
        require_think_tag: bool = True,
        require_answer_tag: bool = True,
        require_think_end: bool = True
    ):
        self.require_think_tag = require_think_tag
        self.require_answer_tag = require_answer_tag
        self.require_think_end = require_think_end
    
    def compute(self, response: str, reference: str = None, **kwargs) -> float:
        """
        计算格式奖励
        
        格式要求：
        1. 必须包含 <|im_start|>think 标签开始思考
        2. 必须包含 <|im_end|> 标签结束思考
        3. 必须包含 <|im_start|>answer 标签开始回答
        4. 必须包含 <|im_end|> 标签结束回答
        """
        score = 0.0
        max_score = 4.0
        
        # 检查think开始标签
        if self.require_think_tag:
            if '<|im_start|>think' in response or '<|im_start|>assistant' in response:
                score += 1.0
        
        # 检查think结束标签
        if self.require_think_end:
            # 查找是否在answer之前有think的结束
            think_end_pattern = r'<\|im_end\|>(?:\n|<\|im_start\|>answer)'
            if re.search(think_end_pattern, response):
                score += 1.0
        
        # 检查answer开始标签
        if self.require_answer_tag:
            if '<|im_start|>answer' in response:
                score += 1.0
        
        # 检查answer结束标签
        if '<|im_end|>' in response:
            # 检查是否在answer之后有结束标签
            answer_end_pattern = r'<\|im_start\|>answer.*?<\|im_end\|>'
            if re.search(answer_end_pattern, response, re.DOTALL):
                score += 1.0
        
        return score / max_score


class LengthPenaltyReward(BaseReward):
    """长度惩罚 - 惩罚过长的响应"""
    
    def __init__(
        self,
        min_length: int = 100,
        max_length: int = 4096,
        penalty_scale: float = 0.02,
        linear_penalty: bool = True
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.penalty_scale = penalty_scale
        self.linear_penalty = linear_penalty
    
    def compute(self, response: str, reference: str = None, **kwargs) -> float:
        """
        计算长度惩罚奖励
        
        Args:
            response: 模型生成的响应
            reference: 参考答案（未使用）
        
        Returns:
            长度惩罚奖励 (负值)
        """
        response_length = len(response)
        
        if response_length < self.min_length:
            # 太短，不惩罚但也不奖励
            return 0.0
        
        if response_length > self.max_length:
            # 超过最大长度，应用惩罚
            excess = response_length - self.max_length
            if self.linear_penalty:
                return -self.penalty_scale * excess
            else:
                # 指数惩罚
                return -self.penalty_scale * (excess ** 2) / 1000
        
        # 在合理范围内
        return 0.0


class StepsReward(BaseReward):
    """步骤奖励 - 鼓励多步推理"""
    
    def __init__(
        self,
        min_steps: int = 2,
        step_markers: List[str] = None,
        reward_per_step: float = 0.05
    ):
        self.min_steps = min_steps
        self.step_markers = step_markers or [
            '第一步', '第二步', '第三步', '第四步', '第五步',
            'step 1', 'step 2', 'step 3', 'step 4', 'step 5',
            '1.', '2.', '3.', '4.', '5.',
            '·', '•', '→', '∴', '∵',
            '因此', '所以', '然后', '接着', '于是'
        ]
        self.reward_per_step = reward_per_step
    
    def compute(self, response: str, reference: str = None, **kwargs) -> float:
        """
        计算步骤奖励
        
        鼓励模型展示清晰的推理步骤
        """
        # 统计步骤标记
        step_count = 0
        for marker in self.step_markers:
            step_count += response.count(marker)
        
        if step_count < self.min_steps:
            return 0.0
        
        # 奖励步数，但有上限
        reward = min(step_count * self.reward_per_step, 0.3)
        return reward


class CoherenceReward(BaseReward):
    """连贯性奖励 - 评估推理的连贯性"""
    
    def __init__(
        self,
        coherence_threshold: float = 0.3
    ):
        self.coherence_threshold = coherence_threshold
    
    def compute(self, response: str, reference: str = None, **kwargs) -> float:
        """
        计算连贯性奖励
        
        检查响应中是否存在明显的逻辑矛盾或重复
        """
        # 检查是否有过多重复
        lines = [l.strip() for l in response.split('\n') if l.strip()]
        
        if len(lines) < 2:
            return 0.0
        
        # 检查重复行
        unique_lines = set(lines)
        repetition_ratio = 1 - len(unique_lines) / len(lines)
        
        if repetition_ratio > 0.5:
            return -0.5  # 严重重复
        
        # 检查是否包含结论
        conclusion_markers = ['所以', '因此', '答案', '综上所述', '所以说', 'result', 'answer']
        has_conclusion = any(marker in response.lower() for marker in conclusion_markers)
        
        if has_conclusion:
            return 0.2
        else:
            return 0.0


class CompositeReward:
    """组合奖励函数"""
    
    def __init__(
        self,
        accuracy_weight: float = 1.0,
        format_weight: float = 0.3,
        length_weight: float = -0.01,
        steps_weight: float = 0.1,
        coherence_weight: float = 0.1
    ):
        self.accuracy_reward = AccuracyReward()
        self.format_reward = FormatReward()
        self.length_penalty = LengthPenaltyReward()
        self.steps_reward = StepsReward()
        self.coherence_reward = CoherenceReward()
        
        self.accuracy_weight = accuracy_weight
        self.format_weight = format_weight
        self.length_weight = length_weight
        self.steps_weight = steps_weight
        self.coherence_weight = coherence_weight
    
    def compute(
        self,
        response: str,
        reference: str,
        return_details: bool = False
    ) -> Union[float, RewardResult]:
        """
        计算组合奖励
        
        Args:
            response: 模型生成的响应
            reference: 参考答案
            return_details: 是否返回详细奖励
        
        Returns:
            奖励值或RewardResult
        """
        # 计算各部分奖励
        accuracy = self.accuracy_reward.compute(response, reference)
        format_score = self.format_reward.compute(response)
        length = self.length_penalty.compute(response)
        steps = self.steps_reward.compute(response)
        coherence = self.coherence_reward.compute(response)
        
        # 加权求和
        total = (
            self.accuracy_weight * accuracy +
            self.format_weight * format_score +
            self.length_weight * length +
            self.steps_weight * steps +
            self.coherence_weight * coherence
        )
        
        if return_details:
            return RewardResult(
                total_reward=total,
                accuracy_reward=accuracy,
                format_reward=format_score,
                length_reward=length,
                steps_reward=steps,
                reward_details={
                    'coherence': coherence,
                    'raw_accuracy': accuracy,
                    'raw_format': format_score
                }
            )
        
        return total
    
    def compute_batch(
        self,
        responses: List[str],
        references: List[str]
    ) -> List[float]:
        """
        批量计算奖励
        
        Args:
            responses: 模型响应列表
            references: 参考答案列表
        
        Returns:
            奖励列表
        """
        return [
            self.compute(response, reference)
            for response, reference in zip(responses, references)
        ]


class MathReward(BaseReward):
    """数学专用奖励 - 通过Python解释器执行验证"""
    
    def __init__(
        self,
        tolerance: float = 1e-6,
        use_sympy: bool = False
    ):
        self.tolerance = tolerance
        self.use_sympy = use_sympy
    
    def compute(self, response: str, reference: str, **kwargs) -> float:
        """通过执行验证数学答案"""
        # 提取答案
        extracted = self._extract_answer(response)
        expected = self._extract_answer(reference)
        
        if not extracted or not expected:
            return 0.0
        
        # 尝试数值计算验证
        try:
            # 尝试执行expected表达式
            expected_val = eval(expected)
            
            # 尝试执行extracted表达式
            extracted_val = eval(extracted)
            
            # 比较
            if abs(expected_val - extracted_val) < self.tolerance:
                return 1.0
        except (SyntaxError, NameError, TypeError, ZeroDivisionError):
            pass
        
        # 回退到基本匹配
        return 1.0 if extracted.strip() == expected.strip() else 0.0
    
    def _extract_answer(self, text: str) -> str:
        """提取答案表达式"""
        # 提取answer标签中的内容
        pattern = r'<\|im_start\|>answer\n?(.*?)(?:<\|im_end\|>|$)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            content = match.group(1).strip()
            # 移除"答案是"等前缀
            for prefix in ['答案是', '答案：', '答案:', 'result =', 'answer =']:
                if content.startswith(prefix):
                    content = content[len(prefix):].strip()
            return content
        
        return text.strip()


def create_reward_function(config) -> CompositeReward:
    """根据配置创建奖励函数"""
    return CompositeReward(
        accuracy_weight=config.reward_accuracy_weight,
        format_weight=config.reward_format_weight,
        length_weight=config.reward_length_weight,
        steps_weight=config.reward_steps_weight
    )
