#!/usr/bin/env python3
"""Evaluate both trained models comprehensively."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from environment.research_env import ResearchEnvironment
import json

print("="*80)
print("EVALUATING BOTH MODELS")
print("="*80)

# Create evaluation environment
eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=999)

# ============================================================================
# EVALUATE DQN
# ============================================================================

print("\n1. Evaluating DQN (best model)...")
try:
    dqn_model = DQN.load("checkpoints/dqn_final_best/best_model.zip")
    dqn_mean, dqn_std = evaluate_policy(
        dqn_model, eval_env, n_eval_episodes=100, deterministic=True
    )
    
    dqn_results = {
        "algorithm": "DQN",
        "mean_reward": float(dqn_mean),
        "std_reward": float(dqn_std),
        "n_episodes": 100
    }
    
    print(f"   DQN Results: {dqn_mean:.2f} ± {dqn_std:.2f}")
    
    # Save results
    with open("results/dqn_final_results.json", "w") as f:
        json.dump(dqn_results, f, indent=2)
    
except Exception as e:
    print(f"   ❌ DQN evaluation failed: {e}")
    dqn_results = None

# ============================================================================
# EVALUATE PPO
# ============================================================================

print("\n2. Evaluating PPO (best model)...")
try:
    ppo_model = PPO.load("checkpoints/ppo_final_best/best_model.zip")
    ppo_mean, ppo_std = evaluate_policy(
        ppo_model, eval_env, n_eval_episodes=100, deterministic=True
    )
    
    ppo_results = {
        "algorithm": "PPO",
        "mean_reward": float(ppo_mean),
        "std_reward": float(ppo_std),
        "n_episodes": 100
    }
    
    print(f"   PPO Results: {ppo_mean:.2f} ± {ppo_std:.2f}")
    
    # Save results
    with open("results/ppo_final_results.json", "w") as f:
        json.dump(ppo_results, f, indent=2)
    
except Exception as e:
    print(f"   ❌ PPO evaluation failed: {e}")
    ppo_results = None

# ============================================================================
# COMPARISON
# ============================================================================

print("\n" + "="*80)
print("COMPARISON")
print("="*80)

if dqn_results and ppo_results:
    print(f"\nDQN: {dqn_results['mean_reward']:.2f} ± {dqn_results['std_reward']:.2f}")
    print(f"PPO: {ppo_results['mean_reward']:.2f} ± {ppo_results['std_reward']:.2f}")
    
    winner = "PPO" if ppo_results['mean_reward'] > dqn_results['mean_reward'] else "DQN"
    diff = abs(ppo_results['mean_reward'] - dqn_results['mean_reward'])
    
    print(f"\n🏆 Winner: {winner} (by {diff:.2f} points)")
    
    # Save comparison
    comparison = {
        "dqn": dqn_results,
        "ppo": ppo_results,
        "winner": winner,
        "difference": float(diff)
    }
    
    with open("results/final_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    
    print("\n✅ Results saved to results/")

print("="*80)