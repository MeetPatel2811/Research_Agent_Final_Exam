#!/usr/bin/env python3
"""Check training progress and current model performance."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from environment.research_env import ResearchEnvironment
from datetime import datetime
import os

print("="*80)
print("TRAINING PROGRESS & CURRENT STATUS")
print("="*80)
print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Check if models exist and their modification times
dqn_path = Path("checkpoints/dqn_final_best/best_model.zip")
ppo_path = Path("checkpoints/ppo_final_best/best_model.zip")

print("Model Files:")
if dqn_path.exists():
    mtime = datetime.fromtimestamp(dqn_path.stat().st_mtime)
    print(f"  DQN:  {mtime.strftime('%H:%M:%S')} ({mtime.strftime('%Y-%m-%d')})")
else:
    print(f"  DQN:  Not found")

if ppo_path.exists():
    mtime = datetime.fromtimestamp(ppo_path.stat().st_mtime)
    print(f"  PPO:  {mtime.strftime('%H:%M:%S')} ({mtime.strftime('%Y-%m-%d')})")
else:
    print(f"  PPO:  Not found")

print()

# Evaluate current models
env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=999)
env = Monitor(env)

print("Current Performance (20 episodes):")
print("-"*80)

# DQN
if dqn_path.exists():
    try:
        dqn = DQN.load(str(dqn_path), env=env)
        dqn_mean, dqn_std = evaluate_policy(dqn, env, n_eval_episodes=20, deterministic=True)
        status = "✅ POSITIVE" if dqn_mean > 0 else "❌ NEGATIVE"
        print(f"DQN:  {dqn_mean:7.2f} ± {dqn_std:.2f}  {status}")
    except Exception as e:
        print(f"DQN:  Error loading - {e}")
else:
    print("DQN:  Model not found")

# PPO
if ppo_path.exists():
    try:
        ppo = PPO.load(str(ppo_path), env=env)
        ppo_mean, ppo_std = evaluate_policy(ppo, env, n_eval_episodes=20, deterministic=True)
        status = "✅ POSITIVE" if ppo_mean > 0 else "❌ NEGATIVE"
        print(f"PPO:  {ppo_mean:7.2f} ± {ppo_std:.2f}  {status}")
    except Exception as e:
        print(f"PPO:  Error loading - {e}")
else:
    print("PPO:  Model not found")

print()
print("="*80)
print("NOTE: Models need to be retrained with the improved reward structure")
print("      for positive rewards. Training is running in the background.")
print("="*80)
