"""
Test Suite for Research Environment

Tests environment functionality, rewards, and state transitions.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environment.research_env import ResearchEnvironment
from environment.source_database import SourceDatabase, Source, SourceType


class TestSourceDatabase:
    """Test source database functionality."""
    
    def test_initialization(self):
        """Test database initialization."""
        db = SourceDatabase(num_sources=50, num_topics=5, seed=42)
        
        assert len(db.sources) == 50
        assert db.num_topics == 5
        assert all(isinstance(s, Source) for s in db.sources)
    
    def test_source_quality_distribution(self):
        """Test that source quality is in valid range."""
        db = SourceDatabase(num_sources=100, seed=42)
        
        qualities = [s.quality for s in db.sources]
        assert all(0 <= q <= 1 for q in qualities)
        assert np.mean(qualities) > 0.5  # Should be biased towards quality
    
    def test_get_source(self):
        """Test retrieving sources."""
        db = SourceDatabase(num_sources=10, seed=42)
        
        source = db.get_source(0)
        assert source is not None
        assert source.id == 0
        
        # Invalid source
        assert db.get_source(100) is None
        assert db.get_source(-1) is None
    
    def test_topic_vectors(self):
        """Test topic vector generation."""
        db = SourceDatabase(num_sources=10, num_topics=5, embedding_dim=32, seed=42)
        
        for topic_id in range(5):
            vector = db.get_topic_vector(topic_id)
            assert vector.shape == (32,)
            assert np.linalg.norm(vector) > 0  # Not zero vector


class TestResearchEnvironment:
    """Test research environment."""
    
    def test_initialization(self):
        """Test environment initialization."""
        env = ResearchEnvironment(num_sources=50, num_topics=5, max_steps=30, seed=42)
        
        assert env.num_sources == 50
        assert env.num_topics == 5
        assert env.max_steps == 30
        assert env.action_space.n == 4 * 50  # 4 action types * 50 sources
    
    def test_reset(self):
        """Test environment reset."""
        env = ResearchEnvironment(seed=42)
        
        obs, info = env.reset()
        
        assert isinstance(obs, np.ndarray)
        assert obs.shape == env.observation_space.shape
        assert 'target_topic' in info
        assert env.step_count == 0
        assert len(env.visited_sources) == 0
    
    def test_step(self):
        """Test environment step."""
        env = ResearchEnvironment(seed=42)
        env.reset()
        
        # Take a read action (action_type=1, source_id=0)
        action = 1 * 100 + 0  # Encoded action
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        assert env.step_count == 1
    
    def test_action_decoding(self):
        """Test action decoding."""
        env = ResearchEnvironment()
        
        # Test various actions
        test_cases = [
            (0, (0, 0)),      # Search source 0
            (100, (1, 0)),    # Read source 0
            (200, (2, 0)),    # Evaluate source 0
            (300, (3, 0)),    # Synthesize with source 0
            (150, (1, 50)),   # Read source 50
            (399, (3, 99)),   # Synthesize with source 99
        ]
        
        for action, expected in test_cases:
            decoded = env._decode_action(action)
            assert decoded == expected, f"Action {action} decoded to {decoded}, expected {expected}"
    
    def test_read_action_adds_source(self):
        """Test that reading adds to visited sources."""
        env = ResearchEnvironment(seed=42)
        env.reset()
        
        # Read source 0
        action = 1 * 100 + 0
        env.step(action)
        
        assert 0 in env.visited_sources
        assert len(env.collected_info) == 1
    
    def test_duplicate_read_penalty(self):
        """Test penalty for reading same source twice."""
        env = ResearchEnvironment(seed=42)
        env.reset()
        
        # Read source 0 first time
        action = 1 * 100 + 0
        _, reward1, _, _, _ = env.step(action)
        
        # Read source 0 again
        env.step_count = 1  # Reset step count for comparison
        _, reward2, _, _, _ = env.step(action)
        
        # Second read should have lower reward
        assert reward2 < reward1
    
    def test_synthesize_requires_sources(self):
        """Test that synthesis requires collected sources."""
        env = ResearchEnvironment(seed=42)
        env.reset()
        
        # Try to synthesize without reading anything
        action = 3 * 100 + 0  # Synthesize action
        _, reward, _, _, _ = env.step(action)
        
        # Should get negative reward
        assert reward < 0
    
    def test_episode_termination(self):
        """Test episode terminates at max steps."""
        env = ResearchEnvironment(max_steps=10, seed=42)
        env.reset()
        
        # Take 10 steps
        for _ in range(10):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
        
        assert truncated  # Episode should be truncated at max steps
    
    def test_reward_structure(self):
        """Test basic reward structure."""
        env = ResearchEnvironment(seed=42)
        env.reset()
        
        # Read a high-quality source
        action = 1 * 100 + 0
        _, reward, _, _, _ = env.step(action)
        
        # Should get positive reward for reading
        # (minus small step penalty)
        assert reward != 0  # Some reward should be given
    
    def test_synthesis_quality_improves(self):
        """Test that synthesis quality improves with more sources."""
        env = ResearchEnvironment(seed=42)
        env.reset()
        
        # Read multiple sources
        for i in range(5):
            action = 1 * 100 + i  # Read different sources
            env.step(action)
        
        initial_quality = env.synthesis_quality
        
        # Synthesize
        action = 3 * 100 + 0
        env.step(action)
        
        # Quality should improve
        assert env.synthesis_quality >= initial_quality
    
    def test_observation_shape_consistency(self):
        """Test observation shape remains consistent."""
        env = ResearchEnvironment(seed=42)
        
        obs1, _ = env.reset()
        shape1 = obs1.shape
        
        # Take some actions
        for _ in range(5):
            action = env.action_space.sample()
            obs2, _, _, _, _ = env.step(action)
            
            assert obs2.shape == shape1, "Observation shape changed"
    
    def test_deterministic_behavior(self):
        """Test that same seed gives same behavior."""
        env1 = ResearchEnvironment(seed=42)
        env2 = ResearchEnvironment(seed=42)
        
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        
        # Initial observations should be identical
        np.testing.assert_array_equal(obs1, obs2)
        
        # Same actions should give same results
        action = 100  # Read source 0
        obs1, reward1, _, _, _ = env1.step(action)
        obs2, reward2, _, _, _ = env2.step(action)
        
        np.testing.assert_array_almost_equal(obs1, obs2)
        assert abs(reward1 - reward2) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])