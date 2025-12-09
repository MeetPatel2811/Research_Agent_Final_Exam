"""Base agent class for research agents."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import numpy as np
from .memory import AgentMemory


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(
        self,
        name: str,
        memory_size: int = 10000,
        seed: Optional[int] = None
    ):
        """Initialize base agent.
        
        Args:
            name: Agent name/identifier
            memory_size: Size of experience buffer
            seed: Random seed
        """
        self.name = name
        self.memory = AgentMemory(experience_buffer_size=memory_size)
        self.rng = np.random.RandomState(seed)
        self.step_count = 0
        self.episode_count = 0
    
    @abstractmethod
    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """Select action given observation.
        
        Args:
            observation: Current observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def update(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool
    ) -> Dict[str, float]:
        """Update agent based on experience.
        
        Args:
            observation: Current observation
            action: Action taken
            reward: Reward received
            next_observation: Next observation
            done: Whether episode ended
            
        Returns:
            Dictionary of update metrics
        """
        pass
    
    def store_experience(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool
    ) -> None:
        """Store experience in memory.
        
        Args:
            observation: Current observation
            action: Action taken
            reward: Reward received
            next_observation: Next observation
            done: Whether episode ended
        """
        # Convert action to int for storage
        action_int = int(action[0]) * 100 + int(action[1])  # Combine multi-discrete
        self.memory.store_experience(
            observation, action_int, reward, next_observation, done
        )
        self.step_count += 1
    
    def end_episode(
        self,
        episode_data: Dict[str, Any]
    ) -> None:
        """Called at end of episode.
        
        Args:
            episode_data: Episode information
        """
        self.episode_count += 1
        self.memory.clear_working_memory()
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save agent to file.
        
        Args:
            path: Save path
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load agent from file.
        
        Args:
            path: Load path
        """
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'name': self.name,
            'total_steps': self.step_count,
            'total_episodes': self.episode_count,
            'memory_size': len(self.memory.experience_buffer)
        }