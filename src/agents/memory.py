"""Memory system for research agents."""

from typing import List, Dict, Any, Optional
from collections import deque
import numpy as np


class ExperienceBuffer:
    """Buffer for storing and sampling experiences."""
    
    def __init__(self, max_size: int = 10000):
        """Initialize experience buffer.
        
        Args:
            max_size: Maximum buffer size
        """
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """Add experience to buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.buffer.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done
        })
    
    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Size of batch to sample
            
        Returns:
            Dictionary of batched experiences
        """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        batch = {
            'states': [],
            'actions': [],
            'rewards': [],
            'next_states': [],
            'dones': []
        }
        
        for idx in indices:
            exp = self.buffer[idx]
            batch['states'].append(exp['state'])
            batch['actions'].append(exp['action'])
            batch['rewards'].append(exp['reward'])
            batch['next_states'].append(exp['next_state'])
            batch['dones'].append(exp['done'])
        
        return {
            'states': np.array(batch['states']),
            'actions': np.array(batch['actions']),
            'rewards': np.array(batch['rewards']),
            'next_states': np.array(batch['next_states']),
            'dones': np.array(batch['dones'])
        }
    
    def __len__(self) -> int:
        """Get buffer size."""
        return len(self.buffer)
    
    def clear(self) -> None:
        """Clear buffer."""
        self.buffer.clear()


class EpisodicMemory:
    """Memory for storing successful strategies and patterns."""
    
    def __init__(self, capacity: int = 100):
        """Initialize episodic memory.
        
        Args:
            capacity: Maximum number of episodes to store
        """
        self.capacity = capacity
        self.episodes: List[Dict[str, Any]] = []
    
    def add_episode(
        self,
        states: List[np.ndarray],
        actions: List[int],
        rewards: List[float],
        total_reward: float,
        info: Dict[str, Any]
    ) -> None:
        """Add episode to memory.
        
        Args:
            states: List of states
            actions: List of actions
            rewards: List of rewards
            total_reward: Total episode reward
            info: Additional episode information
        """
        episode = {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'total_reward': total_reward,
            'length': len(states),
            'info': info
        }
        
        self.episodes.append(episode)
        
        # Keep only best episodes if over capacity
        if len(self.episodes) > self.capacity:
            self.episodes.sort(key=lambda x: x['total_reward'], reverse=True)
            self.episodes = self.episodes[:self.capacity]
    
    def get_best_episodes(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get n best episodes.
        
        Args:
            n: Number of episodes to return
            
        Returns:
            List of best episodes
        """
        sorted_episodes = sorted(
            self.episodes,
            key=lambda x: x['total_reward'],
            reverse=True
        )
        return sorted_episodes[:n]
    
    def get_similar_episodes(
        self,
        current_state: np.ndarray,
        n: int = 5
    ) -> List[Dict[str, Any]]:
        """Get episodes with similar starting states.
        
        Args:
            current_state: Current state vector
            n: Number of episodes to return
            
        Returns:
            List of similar episodes
        """
        if not self.episodes:
            return []
        
        # Calculate similarity based on first state
        similarities = []
        for episode in self.episodes:
            first_state = episode['states'][0]
            similarity = np.dot(current_state, first_state) / (
                np.linalg.norm(current_state) * np.linalg.norm(first_state) + 1e-8
            )
            similarities.append((episode, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return [ep for ep, _ in similarities[:n]]
    
    def clear(self) -> None:
        """Clear all episodes."""
        self.episodes.clear()
    
    def __len__(self) -> int:
        """Get number of stored episodes."""
        return len(self.episodes)


class WorkingMemory:
    """Short-term working memory for current task."""
    
    def __init__(self, capacity: int = 20):
        """Initialize working memory.
        
        Args:
            capacity: Maximum items to store
        """
        self.capacity = capacity
        self.items: deque = deque(maxlen=capacity)
        self.context: Dict[str, Any] = {}
    
    def add(self, item: Dict[str, Any]) -> None:
        """Add item to working memory.
        
        Args:
            item: Item to store
        """
        self.items.append(item)
    
    def get_recent(self, n: int = 5) -> List[Dict[str, Any]]:
        """Get n most recent items.
        
        Args:
            n: Number of items to return
            
        Returns:
            List of recent items
        """
        return list(self.items)[-n:]
    
    def update_context(self, key: str, value: Any) -> None:
        """Update context information.
        
        Args:
            key: Context key
            value: Context value
        """
        self.context[key] = value
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """Get context value.
        
        Args:
            key: Context key
            default: Default value if key not found
            
        Returns:
            Context value
        """
        return self.context.get(key, default)
    
    def clear(self) -> None:
        """Clear working memory."""
        self.items.clear()
        self.context.clear()


class AgentMemory:
    """Complete memory system for research agent."""
    
    def __init__(
        self,
        experience_buffer_size: int = 10000,
        episodic_capacity: int = 100,
        working_capacity: int = 20
    ):
        """Initialize agent memory.
        
        Args:
            experience_buffer_size: Size of experience buffer
            episodic_capacity: Capacity of episodic memory
            working_capacity: Capacity of working memory
        """
        self.experience_buffer = ExperienceBuffer(experience_buffer_size)
        self.episodic_memory = EpisodicMemory(episodic_capacity)
        self.working_memory = WorkingMemory(working_capacity)
    
    def store_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """Store experience in buffer."""
        self.experience_buffer.add(state, action, reward, next_state, done)
    
    def store_episode(
        self,
        states: List[np.ndarray],
        actions: List[int],
        rewards: List[float],
        info: Dict[str, Any]
    ) -> None:
        """Store complete episode in episodic memory."""
        total_reward = sum(rewards)
        self.episodic_memory.add_episode(
            states, actions, rewards, total_reward, info
        )
    
    def sample_experiences(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample batch from experience buffer."""
        return self.experience_buffer.sample(batch_size)
    
    def get_best_strategies(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get best performing episodes."""
        return self.episodic_memory.get_best_episodes(n)
    
    def clear_working_memory(self) -> None:
        """Clear working memory."""
        self.working_memory.clear()
    
    def has_enough_experiences(self, min_size: int) -> bool:
        """Check if enough experiences for training."""
        return len(self.experience_buffer) >= min_size