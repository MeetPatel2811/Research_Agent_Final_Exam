"""
Simplified Research Environment
Easier for DQN to learn while still demonstrating RL principles.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any, Tuple

from .source_database import SourceDatabase


class SimpleResearchEnvironment(gym.Env):
    """
    Simplified research environment that's learnable by DQN.
    
    Simplifications:
    1. Fewer action types (2 instead of 4: Read and Synthesize)
    2. Intermediate rewards (not just terminal)
    3. Clearer reward structure
    4. Automatic quality calculation
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        num_sources: int = 50,  # Reduced from 100
        num_topics: int = 10,
        max_steps: int = 30,  # Reduced from 50
        embedding_dim: int = 64,
        seed: Optional[int] = None
    ):
        super().__init__()
        self.num_sources = num_sources
        self.num_topics = num_topics
        self.max_steps = max_steps
        self.embedding_dim = embedding_dim
        self.rng = np.random.RandomState(seed)
        
        self.source_db = SourceDatabase(num_sources, num_topics, embedding_dim, seed)
        
        # SIMPLIFIED: Only 2 action types
        # 0-49: Read source 0-49
        # 50-99: Synthesize (source_id used as synthesis type)
        self.action_space = spaces.Discrete(num_sources * 2)
        
        # Observation space
        obs_dim = embedding_dim + num_sources + 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State
        self.current_query: Optional[np.ndarray] = None
        self.target_topic: Optional[int] = None
        self.visited_sources: set = set()
        self.collected_info: list = []
        self.synthesis_quality: float = 0.0
        self.step_count: int = 0
        self.has_synthesized: bool = False
    
    def _decode_action(self, action: int) -> Tuple[str, int]:
        """Decode action into (action_type, source_id)."""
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
        
        self.visited_sources = set()
        self.collected_info = []
        self.synthesis_quality = 0.0
        self.step_count = 0
        self.has_synthesized = False
        
        return self._get_observation(), self._get_info()
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute step with immediate rewards."""
        action_type, source_id = self._decode_action(int(action))
        
        reward = 0.0
        self.step_count += 1
        
        if action_type == "read":
            reward = self._execute_read(source_id)
        elif action_type == "synthesize":
            reward = self._execute_synthesize()
        
        # No step penalty - let agent take time to explore
        
        terminated = False
        truncated = self.step_count >= self.max_steps
        
        # Terminal reward
        if truncated:
            if not self.has_synthesized:
                # Must attempt synthesis
                reward -= 30.0
            else:
                # Reward based on final quality
                if self.synthesis_quality >= 0.7:
                    reward += 30.0
                elif self.synthesis_quality >= 0.5:
                    reward += 15.0
                elif self.synthesis_quality >= 0.3:
                    reward += 5.0
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()
    
    def _execute_read(self, source_id: int) -> float:
        """Read a source - immediate reward."""
        source = self.source_db.get_source(source_id)
        if source is None:
            return -0.5
        
        # Penalize re-reading
        if source_id in self.visited_sources:
            return -0.3
        
        # Add to visited
        self.visited_sources.add(source_id)
        
        # Calculate value
        relevance = source.get_relevance_to_query(self.current_query)
        quality = source.quality
        value = (relevance + quality) / 2.0
        
        self.collected_info.append({
            "source_id": source_id,
            "quality": quality,
            "relevance": relevance,
            "value": value
        })
        
        # IMMEDIATE REWARD for reading good sources
        immediate_reward = value * 2.0 - source.access_cost
        
        # BONUS: Extra reward if this is a particularly good source
        if value > 0.7:
            immediate_reward += 1.0
        
        return immediate_reward
    
    def _execute_synthesize(self) -> float:
        """Synthesize information - updates quality."""
        # Need at least 3 sources
        if len(self.collected_info) < 3:
            return -2.0
        
        # Mark that synthesis was attempted
        self.has_synthesized = True
        
        # Calculate quality
        total_relevance = sum(info["relevance"] for info in self.collected_info)
        avg_quality = np.mean([info["quality"] for info in self.collected_info])
        num_sources = len(self.collected_info)
        
        # Quality formula
        new_quality = (
            0.4 * min(total_relevance / 5.0, 1.0) +
            0.4 * avg_quality +
            0.2 * min(num_sources / 15.0, 1.0)
        )
        
        # Update synthesis quality
        old_quality = self.synthesis_quality
        self.synthesis_quality = max(self.synthesis_quality, new_quality)
        improvement = self.synthesis_quality - old_quality
        
        # IMMEDIATE REWARD for synthesis
        if improvement > 0:
            # Good synthesis gets immediate positive feedback
            synth_reward = improvement * 15.0
            
            # Extra bonus for high quality
            if self.synthesis_quality > 0.7:
                synth_reward += 5.0
            
            return synth_reward
        else:
            # Redundant synthesis
            return -0.5
    
    def _get_observation(self) -> np.ndarray:
        """Get observation."""
        obs = list(self.current_query)
        
        # Visited sources
        visited_vec = np.zeros(self.num_sources)
        for source_id in self.visited_sources:
            visited_vec[source_id] = 1.0
        obs.extend(visited_vec)
        
        # State features
        obs.extend([
            self.synthesis_quality,
            len(self.visited_sources) / self.num_sources,
            float(self.has_synthesized),
            self.step_count / self.max_steps
        ])
        
        # Average collected quality
        if self.collected_info:
            obs.extend([
                np.mean([info["quality"] for info in self.collected_info]),
                np.mean([info["relevance"] for info in self.collected_info])
            ])
        else:
            obs.extend([0.0, 0.0])
        
        # Padding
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
        }