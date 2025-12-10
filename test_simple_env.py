#!/usr/bin/env python3
"""Test models trained on simple environment."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from environment.research_env_simple import SimpleResearchEnvironment
import numpy as np
from collections import Counter
import argparse


def test_model(model_path, algorithm, n_episodes=10):
    """Test a trained model."""
    
    print("="*70)
    print(f"TESTING {algorithm.upper()} MODEL")
    print("="*70)
    print(f"Model: {model_path}")
    print("="*70)
    
    # Load model
    env = SimpleResearchEnvironment(num_sources=50, max_steps=30, seed=999)
    
    if algorithm == "dqn":
        model = DQN.load(model_path)
    else:
        model = PPO.load(model_path)
    
    # Test episodes
    all_rewards = []
    all_qualities = []
    all_sources = []
    all_actions = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0
        ep_actions = []
        
        for step in range(30):
            action, _ = model.predict(obs, deterministic=True)
            action_type, source_id = env._decode_action(int(action))
            
            ep_actions.append(action_type)
            
            obs, reward, done, trunc, info = env.step(action)
            ep_reward += reward
            
            if done or trunc:
                break
        
        all_rewards.append(ep_reward)
        all_qualities.append(info['synthesis_quality'])
        all_sources.append(info['visited_sources'])
        all_actions.extend(ep_actions)
        
        print(f"\nEpisode {ep+1}:")
        print(f"  Reward: {ep_reward:.2f}")
        print(f"  Quality: {info['synthesis_quality']:.3f}")
        print(f"  Sources: {info['visited_sources']}")
        print(f"  Actions: {Counter(ep_actions)}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    avg_reward = np.mean(all_rewards)
    avg_quality = np.mean(all_qualities)
    avg_sources = np.mean(all_sources)
    
    print(f"\nAverage Reward: {avg_reward:.2f} ± {np.std(all_rewards):.2f}")
    print(f"Average Quality: {avg_quality:.3f} ± {np.std(all_qualities):.3f}")
    print(f"Average Sources: {avg_sources:.1f} ± {np.std(all_sources):.1f}")
    
    action_counts = Counter(all_actions)
    total = len(all_actions)
    print(f"\nAction Distribution:")
    for action_type in ["read", "synthesize"]:
        count = action_counts.get(action_type, 0)
        pct = (count / total) * 100 if total > 0 else 0
        print(f"  {action_type.capitalize()}: {count} ({pct:.1f}%)")
    
    # Validation
    print("\n" + "="*70)
    print("VALIDATION")
    print("="*70)
    
    checks_passed = 0
    
    if avg_quality > 0.3:
        print("✅ Synthesis quality > 0.3")
        checks_passed += 1
    else:
        print(f"❌ Synthesis quality too low ({avg_quality:.3f})")
    
    if avg_sources >= 3:
        print("✅ Visiting multiple sources")
        checks_passed += 1
    else:
        print(f"❌ Not enough sources ({avg_sources:.1f})")
    
    if avg_reward > 0:
        print("✅ Positive mean reward")
        checks_passed += 1
    else:
        print(f"❌ Negative mean reward ({avg_reward:.2f})")
    
    synthesize_pct = (action_counts.get("synthesize", 0) / total) * 100
    if 5 <= synthesize_pct <= 40:
        print("✅ Reasonable synthesis frequency")
        checks_passed += 1
    else:
        print(f"❌ Synthesis frequency off ({synthesize_pct:.1f}%)")
    
    print(f"\n{'='*70}")
    print(f"RESULT: {checks_passed}/4 checks passed")
    print("="*70)
    
    if checks_passed >= 3:
        print("✅ MODEL LEARNED SUCCESSFULLY!")
    else:
        print("❌ Model needs more training")
    
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--algorithm", required=True, choices=["dqn", "ppo"])
    parser.add_argument("--episodes", type=int, default=10)
    
    args = parser.parse_args()
    test_model(args.model, args.algorithm, args.episodes)