"""Metrics tracking and evaluation utilities."""

from typing import Dict, List, Optional, Any
import numpy as np
from collections import defaultdict
import json
from pathlib import Path


class MetricsTracker:
    """Track and compute metrics during training and evaluation."""
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.custom_metrics: Dict[str, List[float]] = defaultdict(list)
        self.step_metrics: Dict[str, List[float]] = defaultdict(list)
    
    def add_episode(
        self,
        reward: float,
        length: int,
        custom_metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """
        Add episode metrics.
        
        Args:
            reward: Total episode reward
            length: Episode length
            custom_metrics: Optional custom metrics dictionary
        """
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        
        if custom_metrics:
            for key, value in custom_metrics.items():
                self.custom_metrics[key].append(value)
    
    def add_step_metric(self, name: str, value: float) -> None:
        """
        Add a step-level metric.
        
        Args:
            name: Metric name
            value: Metric value
        """
        self.step_metrics[name].append(value)
    
    def get_episode_stats(self, last_n: Optional[int] = None) -> Dict[str, float]:
        """
        Get episode statistics.
        
        Args:
            last_n: Optional number of last episodes to consider
            
        Returns:
            Dictionary of statistics
        """
        rewards = self.episode_rewards[-last_n:] if last_n else self.episode_rewards
        lengths = self.episode_lengths[-last_n:] if last_n else self.episode_lengths
        
        if not rewards:
            return {}
        
        stats = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'mean_length': np.mean(lengths),
            'total_episodes': len(self.episode_rewards)
        }
        
        # Add custom metrics
        for key, values in self.custom_metrics.items():
            if values:
                custom_values = values[-last_n:] if last_n else values
                stats[f'mean_{key}'] = np.mean(custom_values)
                stats[f'std_{key}'] = np.std(custom_values)
        
        return stats
    
    def get_moving_average(
        self,
        metric: str = 'reward',
        window: int = 100
    ) -> List[float]:
        """
        Calculate moving average of a metric.
        
        Args:
            metric: Metric name ('reward' or 'length')
            window: Window size for moving average
            
        Returns:
            List of moving average values
        """
        data = self.episode_rewards if metric == 'reward' else self.episode_lengths
        
        if len(data) < window:
            return data
        
        moving_avg = []
        for i in range(len(data) - window + 1):
            moving_avg.append(np.mean(data[i:i+window]))
        
        return moving_avg
    
    def save(self, filepath: str) -> None:
        """
        Save metrics to file.
        
        Args:
            filepath: Path to save file
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'custom_metrics': {k: list(v) for k, v in self.custom_metrics.items()},
            'step_metrics': {k: list(v) for k, v in self.step_metrics.items()}
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str) -> None:
        """
        Load metrics from file.
        
        Args:
            filepath: Path to load file
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.episode_rewards = data['episode_rewards']
        self.episode_lengths = data['episode_lengths']
        self.custom_metrics = defaultdict(list, data['custom_metrics'])
        self.step_metrics = defaultdict(list, data.get('step_metrics', {}))
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.episode_rewards = []
        self.episode_lengths = []
        self.custom_metrics = defaultdict(list)
        self.step_metrics = defaultdict(list)


class PerformanceEvaluator:
    """Evaluate agent performance across different dimensions."""
    
    @staticmethod
    def compute_learning_efficiency(
        rewards: List[float],
        window: int = 100
    ) -> float:
        """
        Compute learning efficiency score.
        
        Args:
            rewards: List of episode rewards
            window: Window for comparison
            
        Returns:
            Learning efficiency score (0-1)
        """
        if len(rewards) < 2 * window:
            return 0.0
        
        early_performance = np.mean(rewards[:window])
        late_performance = np.mean(rewards[-window:])
        
        # Normalize improvement
        improvement = (late_performance - early_performance) / max(abs(early_performance), 1.0)
        return max(0.0, min(1.0, improvement))
    
    @staticmethod
    def compute_stability(rewards: List[float], window: int = 100) -> float:
        """
        Compute stability score based on variance.
        
        Args:
            rewards: List of episode rewards
            window: Window for analysis
            
        Returns:
            Stability score (0-1), higher is more stable
        """
        if len(rewards) < window:
            return 0.0
        
        recent_rewards = rewards[-window:]
        std = np.std(recent_rewards)
        mean = np.abs(np.mean(recent_rewards))
        
        # Coefficient of variation (lower is better)
        cv = std / max(mean, 1.0)
        
        # Convert to 0-1 score (1 is most stable)
        stability = np.exp(-cv)
        return stability
    
    @staticmethod
    def compute_convergence_rate(rewards: List[float]) -> Dict[str, Any]:
        """
        Analyze convergence properties.
        
        Args:
            rewards: List of episode rewards
            
        Returns:
            Dictionary with convergence metrics
        """
        if len(rewards) < 10:
            return {'converged': False, 'convergence_step': None}
        
        # Simple convergence detection: check if last 20% has low variance
        window = max(10, len(rewards) // 5)
        recent = rewards[-window:]
        
        mean_recent = np.mean(recent)
        std_recent = np.std(recent)
        
        # Consider converged if CV < 0.1
        cv = std_recent / max(abs(mean_recent), 1.0)
        converged = cv < 0.1
        
        # Find approximate convergence point
        convergence_step = None
        if converged:
            for i in range(len(rewards) - window, 0, -1):
                segment = rewards[i:i+window]
                if len(segment) == window:
                    seg_std = np.std(segment)
                    seg_mean = np.mean(segment)
                    seg_cv = seg_std / max(abs(seg_mean), 1.0)
                    if seg_cv >= 0.15:  # Threshold for "not converged"
                        convergence_step = i + window
                        break
        
        return {
            'converged': converged,
            'convergence_step': convergence_step,
            'final_cv': cv,
            'final_mean': mean_recent,
            'final_std': std_recent
        }