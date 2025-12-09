"""Tests for RL algorithms."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environment.research_env import ResearchEnvironment
from utils.config import ProjectConfig


class TestRLTrainers:
    """Test RL training functionality."""
    
    def test_environment_compatibility(self):
        """Test that environment works with RL algorithms."""
        env = ResearchEnvironment(seed=42)
        
        obs, info = env.reset()
        
        # Take some random actions
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
        
        # Should complete without errors
        assert True
    
    def test_config_loading(self):
        """Test configuration loading."""
        config = ProjectConfig()
        
        assert config.training.total_timesteps > 0
        assert config.dqn.learning_rate > 0
        assert config.ppo.learning_rate > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])