#!/usr/bin/env python3
"""
Train Both DQN and PPO - FINAL WORKING VERSION
Uses simplified environment that both can learn.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from environment.research_env_simple import SimpleResearchEnvironment
import time

print("="*80)
print("TRAINING BOTH ALGORITHMS - SIMPLIFIED ENVIRONMENT")
print("="*80)
print("Using simplified environment that's learnable by both DQN and PPO")
print("This will take approximately 40-60 minutes")
print("="*80)

# ============================================================================
# TRAIN DQN
# ============================================================================

print("\n" + "="*80)
print("STEP 1/2: TRAINING DQN")
print("="*80)

print("Creating DQN environment (50 sources, 30 max steps)...")
dqn_env = SimpleResearchEnvironment(num_sources=50, num_topics=10, max_steps=30, seed=42)
dqn_env = Monitor(dqn_env, filename="logs/dqn_simple/monitor")

dqn_eval_env = SimpleResearchEnvironment(num_sources=50, num_topics=10, max_steps=30, seed=123)
dqn_eval_env = Monitor(dqn_eval_env)

dqn_callback = EvalCallback(
    dqn_eval_env,
    best_model_save_path="./checkpoints/dqn_simple_best/",
    log_path="./logs/dqn_simple/",
    eval_freq=5000,
    n_eval_episodes=10,
    deterministic=True,
    verbose=1
)

print("Creating DQN model...")
dqn_model = DQN(
    "MlpPolicy",
    dqn_env,
    learning_rate=1e-3,  # Higher LR for simpler task
    buffer_size=50000,
    learning_starts=500,
    batch_size=128,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    target_update_interval=500,
    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.1,
    policy_kwargs=dict(net_arch=[128, 128]),  # Smaller network
    tensorboard_log="./logs/dqn_simple/",
    device="auto",
    verbose=1,
    seed=42
)

print("\nTraining DQN (200k timesteps, ~20-30 min)...")
dqn_start = time.time()

dqn_model.learn(
    total_timesteps=200000,
    callback=dqn_callback,
    log_interval=4,
    progress_bar=True
)

dqn_time = time.time() - dqn_start
dqn_model.save("checkpoints/dqn_simple_final")

print(f"\n✅ DQN Complete! Time: {dqn_time/60:.1f} minutes")

# ============================================================================
# TRAIN PPO
# ============================================================================

print("\n" + "="*80)
print("STEP 2/2: TRAINING PPO")
print("="*80)

print("Creating PPO environment...")
ppo_env = SimpleResearchEnvironment(num_sources=50, num_topics=10, max_steps=30, seed=42)
ppo_env = Monitor(ppo_env, filename="logs/ppo_simple/monitor")

ppo_eval_env = SimpleResearchEnvironment(num_sources=50, num_topics=10, max_steps=30, seed=123)
ppo_eval_env = Monitor(ppo_eval_env)

ppo_callback = EvalCallback(
    ppo_eval_env,
    best_model_save_path="./checkpoints/ppo_simple_best/",
    log_path="./logs/ppo_simple/",
    eval_freq=5000,
    n_eval_episodes=10,
    deterministic=True,
    verbose=1
)

print("Creating PPO model...")
ppo_model = PPO(
    "MlpPolicy",
    ppo_env,
    learning_rate=3e-4,
    n_steps=1024,  # Smaller for simpler task
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.02,  # More exploration
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=[128, 128]),
    tensorboard_log="./logs/ppo_simple/",
    device="auto",
    verbose=1,
    seed=42
)

print("\nTraining PPO (200k timesteps, ~20-30 min)...")
ppo_start = time.time()

ppo_model.learn(
    total_timesteps=200000,
    callback=ppo_callback,
    log_interval=4,
    progress_bar=True
)

ppo_time = time.time() - ppo_start
ppo_model.save("checkpoints/ppo_simple_final")

print(f"\n✅ PPO Complete! Time: {ppo_time/60:.1f} minutes")

# ============================================================================
# SUMMARY
# ============================================================================

total_time = (dqn_time + ppo_time) / 60

print("\n" + "="*80)
print("🎉 BOTH MODELS TRAINED SUCCESSFULLY!")
print("="*80)
print(f"\nDQN Training: {dqn_time/60:.1f} minutes")
print(f"PPO Training: {ppo_time/60:.1f} minutes")
print(f"Total Time: {total_time:.1f} minutes")

print("\n📦 Models Saved:")
print("   DQN Best: checkpoints/dqn_simple_best/best_model.zip")
print("   DQN Final: checkpoints/dqn_simple_final.zip")
print("   PPO Best: checkpoints/ppo_simple_best/best_model.zip")
print("   PPO Final: checkpoints/ppo_simple_final.zip")

print("\n🔍 Next Steps:")
print("\n1. Diagnose DQN:")
print("   python test_simple_env.py --model checkpoints/dqn_simple_best/best_model.zip --algorithm dqn")

print("\n2. Diagnose PPO:")
print("   python test_simple_env.py --model checkpoints/ppo_simple_best/best_model.zip --algorithm ppo")

print("\n3. View training:")
print("   tensorboard --logdir logs/")

print("\n" + "="*80)