#!/usr/bin/env python3
"""
Quick test to verify the improved reward structure.
Runs a few episodes to check if rewards are positive.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from environment.research_env import ResearchEnvironment
import numpy as np

print("="*80)
print("TESTING IMPROVED REWARD STRUCTURE")
print("="*80)

# Create environment
env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)

# Test with random actions (simulating exploration)
print("\nTesting with random actions (simulating DQN exploration)...")
print("-"*80)

episode_rewards = []
synthesis_qualities = []
sources_visited_list = []

for episode in range(10):
    obs, info = env.reset()
    episode_reward = 0.0
    step_count = 0
    
    # Random actions (simulating exploration)
    for step in range(50):
        # Random action
        action = np.random.randint(0, env.action_space.n)
        obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        step_count += 1
        
        if done or truncated:
            break
    
    episode_rewards.append(episode_reward)
    synthesis_qualities.append(info.get('synthesis_quality', 0.0))
    sources_visited_list.append(info.get('visited_sources', 0))
    
    print(f"Episode {episode+1:2d}: Reward={episode_reward:7.2f}, "
          f"Quality={info.get('synthesis_quality', 0.0):.3f}, "
          f"Sources={info.get('visited_sources', 0):2d}")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"Mean Reward:     {np.mean(episode_rewards):7.2f} ± {np.std(episode_rewards):.2f}")
print(f"Min Reward:      {np.min(episode_rewards):7.2f}")
print(f"Max Reward:      {np.max(episode_rewards):7.2f}")
print(f"Positive Episodes: {sum(1 for r in episode_rewards if r > 0)}/{len(episode_rewards)}")
print(f"Mean Synthesis Quality: {np.mean(synthesis_qualities):.3f}")
print(f"Mean Sources Visited: {np.mean(sources_visited_list):.1f}")

if np.mean(episode_rewards) > 0:
    print("\n✅ SUCCESS: Mean reward is positive!")
    print("   The improved reward structure is working correctly.")
else:
    print("\n⚠️  WARNING: Mean reward is still negative.")
    print("   But individual episodes may be positive with better actions.")

print("="*80)
