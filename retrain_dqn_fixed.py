#!/usr/bin/env python3
"""Retrain DQN with fixed environment."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from environment.research_env import ResearchEnvironment
import time

print("="*70)
print("RETRAINING DQN WITH FIXED ENVIRONMENT")
print("="*70)

# Create environments
print("\n1. Creating environments...")
env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)
env = Monitor(env)

eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=123)
eval_env = Monitor(eval_env)

print("✅ Environments created")

# Callbacks
print("\n2. Setting up callbacks...")
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./checkpoints/dqn_fixed_best/",
    log_path="./logs/dqn_fixed/",
    eval_freq=5000,
    n_eval_episodes=10,
    deterministic=True,
    render=False,
    verbose=1
)

checkpoint_callback = CheckpointCallback(
    save_freq=25000,
    save_path="./checkpoints/dqn_fixed/",
    name_prefix="dqn_fixed_checkpoint"
)

print("✅ Callbacks ready")

# Create model
print("\n3. Creating DQN model...")
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    buffer_size=50000,
    learning_starts=500,
    batch_size=128,
    gamma=0.99,
    train_freq=1,
    gradient_steps=2,
    target_update_interval=500,
    exploration_fraction=0.5,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.1,
    policy_kwargs=dict(net_arch=[256, 256]),
    tensorboard_log="./logs/dqn_fixed/",
    device="auto",
    verbose=1,
    seed=42
)

print("✅ Model created")

# Train
print("\n" + "="*70)
print("4. STARTING TRAINING")
print("="*70)
print("Timesteps: 200,000")
print("Estimated time: 30-45 minutes")
print("Monitor with: tensorboard --logdir logs/dqn_fixed/")
print("="*70)

start_time = time.time()

model.learn(
    total_timesteps=200000,
    callback=[eval_callback, checkpoint_callback],
    log_interval=10,
    progress_bar=True
)

training_time = time.time() - start_time

# Save
print("\n5. Saving model...")
model.save("checkpoints/dqn_fixed_final")

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print(f"Training time: {training_time/60:.1f} minutes")
print(f"Model saved to: checkpoints/dqn_fixed_final.zip")
print("\nNext steps:")
print("  1. Diagnose: python diagnose_model.py --model checkpoints/dqn_fixed_final.zip --algorithm dqn")
print("  2. Evaluate: python experiments/evaluate.py --model checkpoints/dqn_fixed_final.zip --algorithm dqn")
print("="*70)