"""Research environment - DISCRETE ACTION SPACE for DQN."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any, Tuple

# Direct import
from .source_database import SourceDatabase

class ResearchEnvironment(gym.Env):
    """Research environment with DISCRETE action space for DQN compatibility."""
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(self, num_sources=100, num_topics=10, max_steps=50, 
                 embedding_dim=64, seed=None):
        super().__init__()
        self.num_sources = num_sources
        self.num_topics = num_topics
        self.max_steps = max_steps
        self.embedding_dim = embedding_dim
        self.rng = np.random.RandomState(seed)
        
        self.source_db = SourceDatabase(num_sources, num_topics, embedding_dim, seed)
        
        # DISCRETE ACTION SPACE: action_type * num_sources + source_id
        self.num_action_types = 4
        self.action_space = spaces.Discrete(self.num_action_types * num_sources)
        
        # Observation space
        obs_dim = embedding_dim + num_sources + 10
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State variables
        self.current_query = None
        self.target_topic = None
        self.visited_sources = set()
        self.collected_info = []
        self.synthesis_quality = 0.0
        self.step_count = 0
    
    def _decode_action(self, action: int) -> Tuple[int, int]:
        """Decode single integer action into (action_type, source_id)."""
        action_type = action // self.num_sources
        source_id = action % self.num_sources
        return action_type, source_id
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        
        self.target_topic = self.rng.randint(0, self.num_topics)
        self.current_query = self.source_db.get_topic_vector(self.target_topic)
        noise = self.rng.randn(self.embedding_dim) * 0.1
        self.current_query = (self.current_query + noise)
        self.current_query = self.current_query / np.linalg.norm(self.current_query)
        
        self.visited_sources = set()
        self.collected_info = []
        self.synthesis_quality = 0.0
        self.step_count = 0
        
        return self._get_observation(), self._get_info()
    
    def step(self, action):
        action_type, source_id = self._decode_action(int(action))
        
        reward = 0.0
        self.step_count += 1
        
        if action_type == 0:
            reward = self._execute_search(source_id)
        elif action_type == 1:
            reward = self._execute_read(source_id)
        elif action_type == 2:
            reward = self._execute_evaluate(source_id)
        elif action_type == 3:
            reward = self._execute_synthesize()
        
        reward -= 0.01
        
        terminated = False
        truncated = self.step_count >= self.max_steps
        
        if truncated:
            reward += self.synthesis_quality * 10.0
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()
    
    def _execute_search(self, source_id):
        source = self.source_db.get_source(source_id)
        if source is None:
            return -0.1
        if source_id not in self.visited_sources:
            relevance = source.get_relevance_to_query(self.current_query)
            return relevance * 0.5
        return -0.05
    
    def _execute_read(self, source_id):
        source = self.source_db.get_source(source_id)
        if source is None:
            return -0.1
        if source_id in self.visited_sources:
            return -0.05
        
        self.visited_sources.add(source_id)
        expected_value = source.get_expected_value(self.current_query)
        
        self.collected_info.append({
            "source_id": source_id,
            "quality": source.quality,
            "relevance": source.get_relevance_to_query(self.current_query),
            "value": expected_value
        })
        
        return expected_value * 2.0 - source.access_cost
    
    def _execute_evaluate(self, source_id):
        source = self.source_db.get_source(source_id)
        if source is None or source_id not in self.visited_sources:
            return -0.1
        return source.quality * 0.3
    
    def _execute_synthesize(self):
        if len(self.collected_info) == 0:
            return -0.2
        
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
        
        return improvement * 5.0
    
    def _get_observation(self):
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
    
    def _get_info(self):
        return {
            "step_count": self.step_count,
            "visited_sources": len(self.visited_sources),
            "synthesis_quality": self.synthesis_quality,
            "target_topic": self.target_topic
        }
