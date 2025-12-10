#!/usr/bin/env python3
"""
Retrain DQN with improved reward structure to achieve positive rewards.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from environment.research_env import ResearchEnvironment
import time

print("="*80)
print("RETRAINING DQN FOR POSITIVE REWARDS")
print("="*80)
print("Using improved reward structure with generous rewards")
print("="*80)

# Create environments
print("\n1. Creating environments...")
dqn_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)
dqn_env = Monitor(dqn_env)

dqn_eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=123)
dqn_eval_env = Monitor(dqn_eval_env)

print("✅ Environments created")

# Callbacks
print("\n2. Setting up callbacks...")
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

print("✅ Callbacks ready")

# Create DQN model with optimized hyperparameters
print("\n3. Creating DQN model with optimized hyperparameters...")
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

print("✅ Model created")
print(f"   Learning rate: 5e-4")
print(f"   Exploration: 50% of training")
print(f"   Train frequency: Every step")

# Train
print("\n" + "="*80)
print("4. STARTING DQN TRAINING")
print("="*80)
print("Timesteps: 300,000")
print("Estimated time: 30-45 minutes")
print("Monitor with: tensorboard --logdir logs/dqn_final/")
print("="*80)

start_time = time.time()

dqn_model.learn(
    total_timesteps=300000,
    callback=[dqn_eval_callback, dqn_checkpoint_callback],
    log_interval=10,
    progress_bar=True
)

training_time = time.time() - start_time

dqn_model.save("checkpoints/dqn_final_trained")
print(f"\n✅ DQN training complete! Time: {training_time/60:.1f} minutes")

# Quick evaluation
print("\n" + "="*80)
print("5. QUICK EVALUATION")
print("="*80)

from stable_baselines3.common.evaluation import evaluate_policy

mean_reward, std_reward = evaluate_policy(
    dqn_model, 
    dqn_eval_env, 
    n_eval_episodes=50, 
    deterministic=True
)

print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")

if mean_reward > 0:
    print("🎉 SUCCESS: DQN achieved positive mean reward!")
else:
    print("⚠️  DQN still has negative reward. May need more training or hyperparameter tuning.")

print("="*80)
print("\nNext steps:")
print("  1. Run full evaluation: python evaluate_and_report.py")
print("  2. Check diagnostic: python diagnose_model.py --model checkpoints/dqn_final_best/best_model.zip --algorithm dqn --episodes 10")
print("="*80)
