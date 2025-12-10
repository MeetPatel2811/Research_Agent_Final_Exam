#!/usr/bin/env python3
"""
Train Both DQN and PPO - Final Version
This script trains both algorithms with proper settings.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from environment.research_env import ResearchEnvironment
import time

print("="*80)
print("TRAINING BOTH DQN AND PPO - FINAL VERSION")
print("="*80)

# ============================================================================
# TRAIN DQN
# ============================================================================

print("\n" + "="*80)
print("STEP 1: TRAINING DQN")
print("="*80)

# Create environments
print("Creating DQN environments...")
dqn_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)
dqn_env = Monitor(dqn_env)

dqn_eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=123)
dqn_eval_env = Monitor(dqn_eval_env)

# Callbacks
dqn_eval_callback = EvalCallback(
    dqn_eval_env,
    best_model_save_path="./checkpoints/dqn_final_best/",
    log_path="./logs/dqn_final/",
    eval_freq=5000,
    n_eval_episodes=20,
    deterministic=True,
    verbose=1
)

dqn_checkpoint_callback = CheckpointCallback(
    save_freq=25000,
    save_path="./checkpoints/dqn_final/",
    name_prefix="dqn_final"
)

# Create DQN model
print("Creating DQN model with optimized hyperparameters for faster learning...")
dqn_model = DQN(
    "MlpPolicy",
    dqn_env,
    learning_rate=5e-4,  # Higher learning rate for faster learning
    buffer_size=100000,
    learning_starts=1000,  # Start learning earlier
    batch_size=128,
    gamma=0.99,
    train_freq=1,  # Train every step for faster learning
    gradient_steps=2,  # More gradient updates per training
    target_update_interval=250,  # More frequent target updates
    exploration_fraction=0.5,  # Balanced exploration (50% of training)
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,  # Less exploration at end for better exploitation
    policy_kwargs=dict(net_arch=[256, 256]),
    tensorboard_log="./logs/dqn_final/",
    device="auto",
    verbose=1,
    seed=42
)

print("\nStarting DQN training (300k timesteps, ~30-45 min)...")
print("Monitor: tensorboard --logdir logs/dqn_final/")
print("-"*80)

dqn_start = time.time()
dqn_model.learn(
    total_timesteps=300000,
    callback=[dqn_eval_callback, dqn_checkpoint_callback],
    log_interval=10,
    progress_bar=True
)
dqn_time = time.time() - dqn_start

dqn_model.save("checkpoints/dqn_final_trained")
print(f"\n✅ DQN training complete! Time: {dqn_time/60:.1f} minutes")

# ============================================================================
# TRAIN PPO
# ============================================================================

print("\n" + "="*80)
print("STEP 2: TRAINING PPO")
print("="*80)

# Create environments
print("Creating PPO environments...")
ppo_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)
ppo_env = Monitor(ppo_env)

ppo_eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=123)
ppo_eval_env = Monitor(ppo_eval_env)

# Callbacks
ppo_eval_callback = EvalCallback(
    ppo_eval_env,
    best_model_save_path="./checkpoints/ppo_final_best/",
    log_path="./logs/ppo_final/",
    eval_freq=5000,
    n_eval_episodes=20,
    deterministic=True,
    verbose=1
)

ppo_checkpoint_callback = CheckpointCallback(
    save_freq=25000,
    save_path="./checkpoints/ppo_final/",
    name_prefix="ppo_final"
)

# Create PPO model
print("Creating PPO model with improved exploration...")
ppo_model = PPO(
    "MlpPolicy",
    ppo_env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.05,  # Increased entropy for more exploration
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=[256, 256]),
    tensorboard_log="./logs/ppo_final/",
    device="auto",
    verbose=1,
    seed=42
)

print("\nStarting PPO training (300k timesteps, ~30-45 min)...")
print("Monitor: tensorboard --logdir logs/ppo_final/")
print("-"*80)

ppo_start = time.time()
ppo_model.learn(
    total_timesteps=300000,
    callback=[ppo_eval_callback, ppo_checkpoint_callback],
    log_interval=10,
    progress_bar=True
)
ppo_time = time.time() - ppo_start

ppo_model.save("checkpoints/ppo_final_trained")
print(f"\n✅ PPO training complete! Time: {ppo_time/60:.1f} minutes")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("TRAINING COMPLETE - SUMMARY")
print("="*80)
print(f"\nDQN Training Time: {dqn_time/60:.1f} minutes")
print(f"PPO Training Time: {ppo_time/60:.1f} minutes")
print(f"Total Time: {(dqn_time + ppo_time)/60:.1f} minutes")

print("\nModels Saved:")
print("  - checkpoints/dqn_final_trained.zip")
print("  - checkpoints/dqn_final_best/best_model.zip")
print("  - checkpoints/ppo_final_trained.zip")
print("  - checkpoints/ppo_final_best/best_model.zip")

print("\nNext Steps:")
print("  1. Diagnose models:")
print("     python diagnose_model.py --model checkpoints/dqn_final_best/best_model.zip --algorithm dqn --episodes 10")
print("     python diagnose_model.py --model checkpoints/ppo_final_best/best_model.zip --algorithm ppo --episodes 10")
print("\n  2. Evaluate models:")
print("     python experiments/evaluate.py --model checkpoints/dqn_final_best/best_model.zip --algorithm dqn --episodes 100")
print("     python experiments/evaluate.py --model checkpoints/ppo_final_best/best_model.zip --algorithm ppo --episodes 100")
print("\n  3. View training:")
print("     tensorboard --logdir logs/")

print("\n" + "="*80)