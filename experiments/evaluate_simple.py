#!/usr/bin/env python3
"""
Evaluate Models Trained on Simple Environment

Usage:
    python experiments/evaluate_simple.py --model checkpoints/dqn_simple_best/best_model.zip --algorithm dqn
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from environment.research_env_simple import SimpleResearchEnvironment  # ← CHANGED
from utils.logger import get_logger


def evaluate_agent_detailed(model, env, n_episodes=100, deterministic=True):
    """Perform detailed evaluation."""
    episode_rewards = []
    episode_lengths = []
    synthesis_qualities = []
    sources_visited_list = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0.0
        episode_length = 0
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        synthesis_qualities.append(info.get('synthesis_quality', 0.0))
        sources_visited_list.append(info.get('visited_sources', 0))
        
        # Progress indicator
        if (episode + 1) % 10 == 0:
            print(f"Progress: {episode + 1}/{n_episodes} episodes", end='\r')
    
    print(f"Progress: {n_episodes}/{n_episodes} episodes")
    
    # Calculate statistics
    results = {
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'min_reward': float(np.min(episode_rewards)),
        'max_reward': float(np.max(episode_rewards)),
        'median_reward': float(np.median(episode_rewards)),
        
        'mean_length': float(np.mean(episode_lengths)),
        'std_length': float(np.std(episode_lengths)),
        
        'mean_synthesis_quality': float(np.mean(synthesis_qualities)),
        'std_synthesis_quality': float(np.std(synthesis_qualities)),
        
        'mean_sources_visited': float(np.mean(sources_visited_list)),
        'std_sources_visited': float(np.std(sources_visited_list)),
        
        'n_episodes': n_episodes,
        'episode_rewards': [float(r) for r in episode_rewards],
        'episode_lengths': [int(l) for l in episode_lengths]
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained agent on simple environment")
    
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--algorithm", type=str, required=True, choices=["dqn", "ppo"])
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes")
    parser.add_argument("--save-results", type=str, default=None, help="Save results path")
    parser.add_argument("--seed", type=int, default=999, help="Random seed")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("AGENT EVALUATION (SIMPLE ENVIRONMENT)")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Episodes: {args.episodes}")
    print("=" * 80)
    
    # Create environment (SIMPLE VERSION)
    print("\nCreating simple environment...")
    env = SimpleResearchEnvironment(
        num_sources=50,
        num_topics=10,
        max_steps=30,
        seed=args.seed
    )
    
    # Load model
    print(f"Loading {args.algorithm.upper()} model...")
    try:
        if args.algorithm == "dqn":
            model = DQN.load(args.model, env=env)
        elif args.algorithm == "ppo":
            model = PPO.load(args.model, env=env)
        
        print("Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        sys.exit(1)
    
    # Run evaluation
    print(f"\nRunning evaluation on {args.episodes} episodes...")
    
    results = evaluate_agent_detailed(
        model=model,
        env=env,
        n_episodes=args.episodes,
        deterministic=True
    )
    
    # Display results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    print(f"\nReward Statistics:")
    print(f"  Mean:   {results['mean_reward']:8.2f} ± {results['std_reward']:.2f}")
    print(f"  Median: {results['median_reward']:8.2f}")
    print(f"  Min:    {results['min_reward']:8.2f}")
    print(f"  Max:    {results['max_reward']:8.2f}")
    
    print(f"\nEpisode Length:")
    print(f"  Mean:   {results['mean_length']:8.2f} ± {results['std_length']:.2f}")
    
    print(f"\nSynthesis Quality:")
    print(f"  Mean:   {results['mean_synthesis_quality']:8.3f} ± {results['std_synthesis_quality']:.3f}")
    
    print(f"\nSources Visited:")
    print(f"  Mean:   {results['mean_sources_visited']:8.2f} ± {results['std_sources_visited']:.2f}")
    
    # Quick validation
    print("\n" + "=" * 80)
    print("QUICK VALIDATION")
    print("=" * 80)
    
    if results['mean_reward'] > 0:
        print("✅ Positive mean reward")
    else:
        print("❌ Negative mean reward")
    
    if results['mean_synthesis_quality'] > 0.3:
        print("✅ Good synthesis quality")
    else:
        print("❌ Low synthesis quality")
    
    if results['mean_sources_visited'] > 3:
        print("✅ Visiting multiple sources")
    else:
        print("❌ Not enough exploration")
    
    print("=" * 80)
    
    # Save results
    if args.save_results:
        save_path = Path(args.save_results)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to: {args.save_results}")
    
    print("=" * 80)


if __name__ == "__main__":
    main()