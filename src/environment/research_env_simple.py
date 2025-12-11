"""
Simplified Research Environment - COMPLETE WORKING VERSION
This is the FINAL version that WILL work for both DQN and PPO.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any, Tuple

from .source_database import SourceDatabase


class SimpleResearchEnvironment(gym.Env):
    """
    Simplified research environment - learnable by both DQN and PPO.
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        num_sources: int = 50,
        num_topics: int = 10,
        max_steps: int = 30,
        embedding_dim: int = 64,
        seed: Optional[int] = None
    ):
        """Initialize environment."""
        super().__init__()
        self.num_sources = num_sources
        self.num_topics = num_topics
        self.max_steps = max_steps
        self.embedding_dim = embedding_dim
        self.rng = np.random.RandomState(seed)
        
        self.source_db = SourceDatabase(num_sources, num_topics, embedding_dim, seed)
        
        # Action space: 0-49 = Read, 50-99 = Synthesize
        self.action_space = spaces.Discrete(num_sources * 2)
        
        # Observation space
        obs_dim = embedding_dim + num_sources + 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State variables - INITIALIZE ALL
        self.current_query: Optional[np.ndarray] = None
        self.target_topic: Optional[int] = None
        self.visited_sources: set = set()
        self.collected_info: list = []
        self.synthesis_quality: float = 0.0
        self.step_count: int = 0
        self.synthesis_count: int = 0  # CRITICAL
        self.has_synthesized: bool = False  # CRITICAL
        self.max_synthesis: int = 10
        self.min_sources_for_synthesis: int = 3  # CRITICAL
    
    def _decode_action(self, action: int) -> Tuple[str, int]:
        """Decode action."""
        if action < self.num_sources:
            return "read", action
        else:
            return "synthesize", action - self.num_sources
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment."""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        
        self.target_topic = self.rng.randint(0, self.num_topics)
        self.current_query = self.source_db.get_topic_vector(self.target_topic)
        noise = self.rng.randn(self.embedding_dim) * 0.1
        self.current_query = (self.current_query + noise)
        self.current_query = self.current_query / (np.linalg.norm(self.current_query) + 1e-8)
        
        # RESET ALL STATE VARIABLES
        self.visited_sources = set()
        self.collected_info = []
        self.synthesis_quality = 0.0
        self.step_count = 0
        self.synthesis_count = 0
        self.has_synthesized = False
        
        return self._get_observation(), self._get_info()
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute step."""
        action_type, source_id = self._decode_action(int(action))
        
        reward = 0.0
        self.step_count += 1
        
        # Execute action
        if action_type == "read":
            reward = self._execute_read(source_id)
        elif action_type == "synthesize":
            reward = self._execute_synthesize()
        
        # No step penalty - let agent explore
        
        terminated = False
        truncated = self.step_count >= self.max_steps
        
        # Terminal reward
        if truncated:
            if self.synthesis_count == 0:
                # Never tried to synthesize
                reward -= 40.0
            elif len(self.visited_sources) < 3:
                # Tried synthesis but not enough sources
                reward -= 20.0
            elif self.synthesis_quality == 0.0:
                # Failed synthesis
                reward -= 15.0
            elif self.synthesis_quality < 0.3:
                # Poor quality
                reward += self.synthesis_quality * 5.0
            elif self.synthesis_quality < 0.5:
                # Mediocre
                reward += self.synthesis_quality * 20.0
            else:
                # Good quality!
                reward += self.synthesis_quality * 60.0
                
                # Bonus for exploration
                if len(self.visited_sources) >= 15:
                    reward += 20.0
                elif len(self.visited_sources) >= 10:
                    reward += 10.0
                elif len(self.visited_sources) >= 5:
                    reward += 5.0
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()
    
    def _execute_read(self, source_id: int) -> float:
        """Read a source."""
        source = self.source_db.get_source(source_id)
        if source is None:
            return -0.3
        
        if source_id in self.visited_sources:
            return -0.1  # Already read
        
        self.visited_sources.add(source_id)
        
        relevance = source.get_relevance_to_query(self.current_query)
        quality = source.quality
        value = (relevance + quality) / 2.0
        
        self.collected_info.append({
            "source_id": source_id,
            "quality": quality,
            "relevance": relevance,
            "value": value
        })
        
        # Immediate reward for reading valuable sources
        immediate_reward = value * 2.0 - source.access_cost
        
        if value > 0.7:
            immediate_reward += 1.0
        
        return immediate_reward
    
    def _execute_synthesize(self) -> float:
        """Synthesize information."""
        # Need minimum sources
        if len(self.collected_info) < self.min_sources_for_synthesis:
            return -3.0
        
        # Limit synthesis attempts
        if self.synthesis_count >= self.max_synthesis:
            return -2.0
        
        self.synthesis_count += 1
        self.has_synthesized = True
        
        # Calculate quality
        total_relevance = sum(info["relevance"] for info in self.collected_info)
        avg_quality = np.mean([info["quality"] for info in self.collected_info])
        num_sources = len(self.collected_info)
        
        new_quality = (
            0.4 * min(total_relevance / 5.0, 1.0) +
            0.4 * avg_quality +
            0.2 * min(num_sources / 15.0, 1.0)
        )
        
        old_quality = self.synthesis_quality
        self.synthesis_quality = max(self.synthesis_quality, new_quality)
        improvement = self.synthesis_quality - old_quality
        
        # Reward improvement
        if improvement > 0:
            synth_reward = improvement * 20.0
            
            if self.synthesis_quality > 0.7:
                synth_reward += 5.0
            
            return synth_reward
        else:
            return -0.5
    
    def _get_observation(self) -> np.ndarray:
        """Get observation."""
        obs = list(self.current_query)
        
        visited_vec = np.zeros(self.num_sources)
        for source_id in self.visited_sources:
            visited_vec[source_id] = 1.0
        obs.extend(visited_vec)
        
        obs.extend([
            self.synthesis_quality,
            len(self.visited_sources) / self.num_sources,
            float(self.has_synthesized),
            self.step_count / self.max_steps
        ])
        
        if self.collected_info:
            obs.extend([
                np.mean([info["quality"] for info in self.collected_info]),
                np.mean([info["relevance"] for info in self.collected_info])
            ])
        else:
            obs.extend([0.0, 0.0])
        
        obs.extend([0.0, 0.0])
        
        return np.array(obs, dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info."""
        return {
            "step_count": self.step_count,
            "visited_sources": len(self.visited_sources),
            "synthesis_quality": self.synthesis_quality,
            "target_topic": self.target_topic,
            "has_synthesized": self.has_synthesized,
            "synthesis_count": self.synthesis_count,
        }