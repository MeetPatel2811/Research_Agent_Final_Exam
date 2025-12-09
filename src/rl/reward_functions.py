"""
Reward Function Engineering

Custom reward functions for the research environment.
"""

from typing import Dict, Any
import numpy as np


class RewardFunction:
    """Base class for reward functions."""
    
    def compute_reward(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        info: Dict[str, Any]
    ) -> float:
        """
        Compute reward for a transition.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Next state
            info: Additional information
            
        Returns:
            Reward value
        """
        raise NotImplementedError


class BasicReward(RewardFunction):
    """Basic reward based on synthesis quality improvement."""
    
    def compute_reward(self, state, action, next_state, info):
        """Reward based on synthesis quality."""
        return info.get('synthesis_quality', 0.0) * 10.0


class ShapedReward(RewardFunction):
    """
    Shaped reward function with multiple components.
    
    Rewards:
    - Reading relevant sources
    - Achieving high synthesis quality
    - Efficient information gathering
    """
    
    def __init__(
        self,
        relevance_weight: float = 0.3,
        quality_weight: float = 0.5,
        efficiency_weight: float = 0.2
    ):
        """
        Initialize shaped reward.
        
        Args:
            relevance_weight: Weight for relevance component
            quality_weight: Weight for quality component
            efficiency_weight: Weight for efficiency component
        """
        self.relevance_weight = relevance_weight
        self.quality_weight = quality_weight
        self.efficiency_weight = efficiency_weight
    
    def compute_reward(self, state, action, next_state, info):
        """Compute multi-component reward."""
        # Quality component
        quality = info.get('synthesis_quality', 0.0)
        quality_reward = quality * self.quality_weight
        
        # Efficiency component (fewer steps is better)
        steps = info.get('step_count', 0)
        max_steps = 50
        efficiency = 1.0 - (steps / max_steps)
        efficiency_reward = efficiency * self.efficiency_weight
        
        # Relevance component
        visited = info.get('visited_sources', 0)
        relevance_reward = min(visited / 10.0, 1.0) * self.relevance_weight
        
        total_reward = quality_reward + efficiency_reward + relevance_reward
        
        return total_reward * 10.0  # Scale up