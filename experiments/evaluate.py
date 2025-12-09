#!/usr/bin/env python3
"""
Evaluate Trained Agents

Comprehensive evaluation script for trained DQN and PPO agents.
Provides detailed statistics and comparisons.

Usage:
    python experiments/evaluate.py --model checkpoints/dqn_final.zip --algorithm dqn
    python experiments/evaluate.py --model checkpoints/ppo_final.zip --algorithm ppo --episodes 100
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from environment.research_env import ResearchEnvironment
from utils.logger import get_logger
from utils.metrics import PerformanceEvaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate trained agent")
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model"
    )
    
    parser.add_argument(
        "--algorithm",
        type=str,
        required=True,
        choices=["dqn", "ppo"],
        help="Algorithm type"
    )
    
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes"
    )
    
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment during evaluation"
    )
    
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic policy"
    )
    
    parser.add_argument(
        "--save-results",
        type=str,
        default="results/evaluation_results.json",
        help="Path to save evaluation results"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=999,
        help="Random seed for evaluation"
    )
    
    return parser.parse_args()


def evaluate_agent_detailed(model, env, n_episodes=100, deterministic=True):
    """
    Perform detailed evaluation of an agent.
    
    Args:
        model: Trained model
        env: Environment
        n_episodes: Number of episodes
        deterministic: Use deterministic policy
        
    Returns:
        Dictionary with detailed statistics
    """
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
    
    # Calculate additional metrics
    evaluator = PerformanceEvaluator()
    results['learning_efficiency'] = evaluator.compute_learning_efficiency(episode_rewards)
    results['stability'] = evaluator.compute_stability(episode_rewards)
    
    return results


def main():
    """Main evaluation function."""
    args = parse_args()
    
    logger = get_logger("evaluate")
    
    print("=" * 80)
    print("AGENT EVALUATION")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Episodes: {args.episodes}")
    print(f"Deterministic: {args.deterministic}")
    print("=" * 80)
    
    # Create environment
    logger.info("Creating environment...")
    env = ResearchEnvironment(
        num_sources=100,
        num_topics=10,
        max_steps=50,
        seed=args.seed
    )
    
    # Load model
    logger.info(f"Loading {args.algorithm.upper()} model...")
    try:
        if args.algorithm == "dqn":
            model = DQN.load(args.model, env=env)
        elif args.algorithm == "ppo":
            model = PPO.load(args.model, env=env)
        else:
            raise ValueError(f"Unknown algorithm: {args.algorithm}")
        
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        sys.exit(1)
    
    # Run evaluation
    print("\nRunning evaluation...")
    print(f"Progress: 0/{args.episodes}", end="\r")
    
    results = evaluate_agent_detailed(
        model=model,
        env=env,
        n_episodes=args.episodes,
        deterministic=args.deterministic
    )
    
    print(f"Progress: {args.episodes}/{args.episodes}")
    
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
    
    print(f"\nPerformance Metrics:")
    print(f"  Learning Efficiency: {results['learning_efficiency']:6.3f}")
    print(f"  Stability Score:     {results['stability']:6.3f}")
    
    print("=" * 80)
    
    # Save results
    if args.save_results:
        save_path = Path(args.save_results)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {args.save_results}")
        logger.info(f"Results saved to {args.save_results}")
    
    logger.info("Evaluation completed successfully")


if __name__ == "__main__":
    main()