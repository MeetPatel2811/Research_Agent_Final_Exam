"""Tests for agent implementations."""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agents.research_agent import ResearchAgent
from agents.memory import AgentMemory, ExperienceBuffer


class TestAgentMemory:
    """Test memory systems."""
    
    def test_experience_buffer(self):
        """Test experience buffer."""
        buffer = ExperienceBuffer(max_size=100)
        
        # Add experiences
        for i in range(10):
            buffer.add(
                state=np.random.randn(10),
                action=i,
                reward=float(i),
                next_state=np.random.randn(10),
                done=False
            )
        
        assert len(buffer) == 10
        
        # Sample
        batch = buffer.sample(5)
        assert len(batch['states']) == 5
    
    def test_agent_memory(self):
        """Test complete agent memory."""
        memory = AgentMemory(experience_buffer_size=100)
        
        # Store experience
        memory.store_experience(
            state=np.random.randn(10),
            action=0,
            reward=1.0,
            next_state=np.random.randn(10),
            done=False
        )
        
        assert memory.has_enough_experiences(1)


class TestResearchAgent:
    """Test research agent."""
    
    def test_initialization(self):
        """Test agent initialization."""
        agent = ResearchAgent(name="TestAgent", seed=42)
        
        assert agent.name == "TestAgent"
        assert agent.strategy in ["exploration", "exploitation"]
    
    def test_action_selection(self):
        """Test action selection."""
        agent = ResearchAgent(seed=42)
        obs = np.random.randn(174)  # Match env observation size
        
        action = agent.select_action(obs, deterministic=False)
        
        assert isinstance(action, np.ndarray)
    
    def test_update(self):
        """Test agent update."""
        agent = ResearchAgent(seed=42)
        
        obs = np.random.randn(174)
        action = np.array([100])
        reward = 1.0
        next_obs = np.random.randn(174)
        done = False
        
        metrics = agent.update(obs, action, reward, next_obs, done)
        
        assert 'reward' in metrics
        assert 'success_rate' in metrics


if __name__ == "__main__":
    pytest.main([__file__, "-v"])