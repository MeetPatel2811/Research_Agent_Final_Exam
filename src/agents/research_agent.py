"""
Research Agent Implementation

This module implements the main research agent that learns to gather and 
synthesize information from multiple sources using reinforcement learning.

The agent maintains memory of past experiences and can leverage them to
improve future decision-making.
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from .base_agent import BaseAgent
from .memory import AgentMemory


class ResearchAgent(BaseAgent):
    """
    Research agent that learns optimal information gathering strategies.
    
    This agent can:
    - Search for relevant information sources
    - Evaluate source quality and relevance
    - Read and process source content
    - Synthesize information into coherent insights
    
    Attributes:
        strategy: Current search strategy ('exploration' or 'exploitation')
        success_rate: Running average of successful information gathering
        source_preferences: Learned preferences for different source types
    """
    
    def __init__(
        self,
        name: str = "ResearchAgent",
        memory_size: int = 10000,
        exploration_weight: float = 0.3,
        quality_threshold: float = 0.6,
        seed: Optional[int] = None
    ):
        """
        Initialize the research agent.
        
        Args:
            name: Agent identifier
            memory_size: Maximum size of experience replay buffer
            exploration_weight: Weight for exploration vs exploitation (0-1)
            quality_threshold: Minimum quality threshold for sources
            seed: Random seed for reproducibility
        """
        super().__init__(name=name, memory_size=memory_size, seed=seed)
        
        # Agent-specific attributes
        self.exploration_weight = exploration_weight
        self.quality_threshold = quality_threshold
        self.strategy = "exploration"  # Start with exploration
        
        # Performance tracking
        self.success_rate = 0.0
        self.total_queries = 0
        self.successful_queries = 0
        
        # Source preferences (learned over time)
        self.source_preferences: Dict[str, float] = {}
        
        # Query history for pattern recognition
        self.query_history: List[Dict[str, Any]] = []
        self.max_query_history = 100
    
    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """
        Select action based on current observation.
        
        This is a placeholder that will be overridden by RL algorithms.
        In standalone mode, uses a heuristic policy.
        
        Args:
            observation: Current state observation
            deterministic: If True, select best action; if False, add exploration
            
        Returns:
            Selected action as numpy array
        """
        # Extract relevant features from observation
        # Note: In practice, this is handled by the RL model
        
        if deterministic or self.rng.random() > self.exploration_weight:
            # Exploitation: use learned policy
            return self._exploit_policy(observation)
        else:
            # Exploration: try new actions
            return self._explore_policy(observation)
    
    def _exploit_policy(self, observation: np.ndarray) -> np.ndarray:
        """
        Exploitation policy: use learned preferences.
        
        Args:
            observation: Current observation
            
        Returns:
            Action based on learned preferences
        """
        # Simple heuristic: prefer reading high-quality sources
        # In practice, this is replaced by trained RL policy
        
        # Action: [action_type, source_id]
        # action_type: 0=search, 1=read, 2=evaluate, 3=synthesize
        
        # Default to reading action
        action_type = 1
        
        # Select best source based on memory
        if self.source_preferences:
            best_source = max(self.source_preferences.items(), key=lambda x: x[1])
            source_id = int(best_source[0].split('_')[1])
        else:
            source_id = self.rng.randint(0, 100)
        
        # Encode as single action (for Discrete action space)
        action = action_type * 100 + source_id
        
        return np.array([action], dtype=np.int32)
    
    def _explore_policy(self, observation: np.ndarray) -> np.ndarray:
        """
        Exploration policy: try random actions.
        
        Args:
            observation: Current observation
            
        Returns:
            Random action
        """
        # Random action type and source
        action_type = self.rng.randint(0, 4)
        source_id = self.rng.randint(0, 100)
        
        # Encode as single action
        action = action_type * 100 + source_id
        
        return np.array([action], dtype=np.int32)
    
    def update(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool
    ) -> Dict[str, float]:
        """
        Update agent based on experience.
        
        This method updates the agent's internal state and preferences
        based on the received reward.
        
        Args:
            observation: Current observation
            action: Action taken
            reward: Reward received
            next_observation: Next observation
            done: Whether episode ended
            
        Returns:
            Dictionary of update metrics
        """
        # Store experience in memory
        self.store_experience(observation, action, reward, next_observation, done)
        
        # Update source preferences based on reward
        if reward > 0:
            # Decode action to get source_id
            action_val = int(action[0])
            source_id = action_val % 100
            source_key = f"source_{source_id}"
            
            # Update preference with exponential moving average
            alpha = 0.1  # Learning rate
            current_pref = self.source_preferences.get(source_key, 0.0)
            self.source_preferences[source_key] = (
                (1 - alpha) * current_pref + alpha * reward
            )
        
        # Update success rate
        if done:
            self.total_queries += 1
            if reward > 0:
                self.successful_queries += 1
            self.success_rate = self.successful_queries / max(self.total_queries, 1)
        
        # Adjust strategy based on performance
        if self.total_queries > 10:
            if self.success_rate > 0.7:
                self.strategy = "exploitation"
                self.exploration_weight = max(0.1, self.exploration_weight * 0.95)
            else:
                self.strategy = "exploration"
                self.exploration_weight = min(0.5, self.exploration_weight * 1.05)
        
        # Return update metrics
        return {
            'reward': reward,
            'success_rate': self.success_rate,
            'exploration_weight': self.exploration_weight,
            'num_preferences': len(self.source_preferences)
        }
    
    def record_query(
        self,
        query_info: Dict[str, Any]
    ) -> None:
        """
        Record information about a completed query.
        
        Args:
            query_info: Dictionary containing query results and metadata
        """
        self.query_history.append(query_info)
        
        # Maintain maximum history size
        if len(self.query_history) > self.max_query_history:
            self.query_history = self.query_history[-self.max_query_history:]
    
    def get_similar_queries(
        self,
        current_query_vector: np.ndarray,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve similar past queries for transfer learning.
        
        Args:
            current_query_vector: Vector representation of current query
            top_k: Number of similar queries to retrieve
            
        Returns:
            List of similar query records
        """
        if not self.query_history:
            return []
        
        # Calculate similarities (cosine similarity)
        similarities = []
        for past_query in self.query_history:
            if 'query_vector' in past_query:
                past_vector = past_query['query_vector']
                similarity = np.dot(current_query_vector, past_vector) / (
                    np.linalg.norm(current_query_vector) * 
                    np.linalg.norm(past_vector) + 1e-8
                )
                similarities.append((past_query, similarity))
        
        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [query for query, _ in similarities[:top_k]]
    
    def save(self, path: str) -> None:
        """
        Save agent state to file.
        
        Args:
            path: Path to save file
        """
        import pickle
        from pathlib import Path
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'name': self.name,
            'exploration_weight': self.exploration_weight,
            'quality_threshold': self.quality_threshold,
            'success_rate': self.success_rate,
            'total_queries': self.total_queries,
            'successful_queries': self.successful_queries,
            'source_preferences': self.source_preferences,
            'query_history': self.query_history,
            'step_count': self.step_count,
            'episode_count': self.episode_count
        }
        
        with open(path, 'wb') as f:
            pickle.dump(state, f)
    
    def load(self, path: str) -> None:
        """
        Load agent state from file.
        
        Args:
            path: Path to load file
        """
        import pickle
        
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        self.name = state['name']
        self.exploration_weight = state['exploration_weight']
        self.quality_threshold = state['quality_threshold']
        self.success_rate = state['success_rate']
        self.total_queries = state['total_queries']
        self.successful_queries = state['successful_queries']
        self.source_preferences = state['source_preferences']
        self.query_history = state['query_history']
        self.step_count = state['step_count']
        self.episode_count = state['episode_count']
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive agent statistics.
        
        Returns:
            Dictionary of agent statistics
        """
        base_stats = super().get_stats()
        
        # Add research agent specific stats
        base_stats.update({
            'success_rate': self.success_rate,
            'total_queries': self.total_queries,
            'successful_queries': self.successful_queries,
            'strategy': self.strategy,
            'exploration_weight': self.exploration_weight,
            'num_learned_preferences': len(self.source_preferences),
            'query_history_size': len(self.query_history)
        })
        
        return base_stats
    
    def __repr__(self) -> str:
        """String representation of the agent."""
        return (
            f"ResearchAgent(name='{self.name}', "
            f"strategy='{self.strategy}', "
            f"success_rate={self.success_rate:.2f}, "
            f"queries={self.total_queries})"
        )