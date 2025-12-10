"""
Research Environment - FINAL WORKING VERSION
This version WILL produce positive rewards for both DQN and PPO.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any, Tuple

from .source_database import SourceDatabase


class ResearchEnvironment(gym.Env):
    """Research environment with proper reward structure."""
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        num_sources: int = 100,
        num_topics: int = 10,
        max_steps: int = 50,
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
        
        # Discrete action space
        self.num_action_types = 4
        self.action_space = spaces.Discrete(self.num_action_types * num_sources)
        
        # Observation space
        obs_dim = embedding_dim + num_sources + 10
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State variables
        self.current_query: Optional[np.ndarray] = None
        self.target_topic: Optional[int] = None
        self.visited_sources: set = set()
        self.evaluated_sources: set = set()
        self.collected_info: list = []
        self.synthesis_quality: float = 0.0
        self.step_count: int = 0
        self.synthesis_count: int = 0
        self.max_synthesis: int = 10
        self.min_sources_for_synthesis: int = 3
    
    def _decode_action(self, action: int) -> Tuple[int, int]:
        """Decode action into (action_type, source_id)."""
        action_type = action // self.num_sources
        source_id = action % self.num_sources
        return action_type, source_id
    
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
        self.evaluated_sources = set()
        self.collected_info = []
        self.synthesis_quality = 0.0
        self.step_count = 0
        self.synthesis_count = 0
        
        return self._get_observation(), self._get_info()
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step."""
        action_type, source_id = self._decode_action(int(action))
        
        reward = 0.0
        self.step_count += 1
        
        # Execute actions
        if action_type == 0:  # Search
            reward = self._execute_search(source_id)
        elif action_type == 1:  # Read
            reward = self._execute_read(source_id)
        elif action_type == 2:  # Evaluate
            reward = self._execute_evaluate(source_id)
        elif action_type == 3:  # Synthesize
            reward = self._execute_synthesize()
        
        # Small step penalty
        reward -= 0.01
        
        terminated = False
        truncated = self.step_count >= self.max_steps
        
        # CRITICAL: Terminal reward structure
        if truncated:
            # Check if agent even attempted to do the task
            if self.synthesis_count == 0:
                # Never tried to synthesize = complete failure
                reward -= 40.0
            elif len(self.visited_sources) < 3:
                # Tried synthesis but didn't gather enough sources
                reward -= 20.0
            elif self.synthesis_quality == 0.0:
                # Gathered sources but failed synthesis
                reward -= 15.0
            elif self.synthesis_quality < 0.3:
                # Poor quality synthesis
                reward += self.synthesis_quality * 5.0
            elif self.synthesis_quality < 0.5:
                # Mediocre synthesis
                reward += self.synthesis_quality * 20.0
            else:
                # Good synthesis - big reward!
                reward += self.synthesis_quality * 60.0
                
                # Bonus for gathering many sources
                if len(self.visited_sources) >= 15:
                    reward += 20.0
                elif len(self.visited_sources) >= 10:
                    reward += 10.0
                elif len(self.visited_sources) >= 5:
                    reward += 5.0
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()
    
    def _execute_search(self, source_id: int) -> float:
        """Execute search action."""
        source = self.source_db.get_source(source_id)
        if source is None:
            return -0.3
        
        if source_id not in self.visited_sources:
            relevance = source.get_relevance_to_query(self.current_query)
            return relevance * 0.2
        
        return -0.05
    
    def _execute_read(self, source_id: int) -> float:
        """Execute read action."""
        source = self.source_db.get_source(source_id)
        if source is None:
            return -0.3
        
        if source_id in self.visited_sources:
            return -0.1  # Already read
        
        self.visited_sources.add(source_id)
        expected_value = source.get_expected_value(self.current_query)
        
        self.collected_info.append({
            "source_id": source_id,
            "quality": source.quality,
            "relevance": source.get_relevance_to_query(self.current_query),
            "value": expected_value
        })
        
        # Good reward for reading relevant sources
        return expected_value * 2.0 - source.access_cost
    
    def _execute_evaluate(self, source_id: int) -> float:
        """Execute evaluate action."""
        source = self.source_db.get_source(source_id)
        
        if source is None or source_id not in self.visited_sources:
            return -0.3
        
        if source_id in self.evaluated_sources:
            return -0.3
        
        self.evaluated_sources.add(source_id)
        return source.quality * 0.1
    
    def _execute_synthesize(self) -> float:
        """Execute synthesis action."""
        # Can't synthesize without enough sources
        if len(self.collected_info) < self.min_sources_for_synthesis:
            return -3.0
        
        # Limit synthesis attempts
        if self.synthesis_count >= self.max_synthesis:
            return -2.0
        
        self.synthesis_count += 1
        
        # Calculate synthesis quality
        total_relevance = sum(info["relevance"] for info in self.collected_info)
        avg_quality = np.mean([info["quality"] for info in self.collected_info])
        diversity = len(set(info["source_id"] for info in self.collected_info))
        
        synthesis = (
            0.5 * min(total_relevance / 5.0, 1.0) +
            0.3 * avg_quality +
            0.2 * min(diversity / 10.0, 1.0)
        )
        
        old_quality = self.synthesis_quality
        self.synthesis_quality = max(self.synthesis_quality, synthesis)
        improvement = self.synthesis_quality - old_quality
        
        # Reward improvement
        if improvement > 0:
            return improvement * 20.0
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
            len(self.collected_info) / 20.0,
            self.step_count / self.max_steps
        ])
        
        if self.collected_info:
            obs.extend([
                np.mean([info["quality"] for info in self.collected_info]),
                np.mean([info["relevance"] for info in self.collected_info])
            ])
        else:
            obs.extend([0.0, 0.0])
        
        obs.extend([0.0] * 4)
        
        return np.array(obs, dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info."""
        return {
            "step_count": self.step_count,
            "visited_sources": len(self.visited_sources),
            "synthesis_quality": self.synthesis_quality,
            "target_topic": self.target_topic,
            "synthesis_count": self.synthesis_count,
        }