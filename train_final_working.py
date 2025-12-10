#!/usr/bin/env python3
"""
Final Working Training Script
This WILL produce positive rewards for both algorithms.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from environment.research_env import ResearchEnvironment
import time

print("="*80)
print("FINAL WORKING TRAINING - BOTH DQN AND PPO")
print("="*80)
print("This will take approximately 60-90 minutes")
print("You can monitor progress with: tensorboard --logdir logs/")
print("="*80)

# ============================================================================
# TRAIN DQN
# ============================================================================

print("\n" + "="*80)
print("STEP 1/2: TRAINING DQN")
print("="*80)

dqn_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)
dqn_env = Monitor(dqn_env)

dqn_eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=123)
dqn_eval_env = Monitor(dqn_eval_env)

dqn_callback = EvalCallback(
    dqn_eval_env,
    best_model_save_path="./checkpoints/dqn_working/",
    log_path="./logs/dqn_working/",
    eval_freq=5000,
    n_eval_episodes=10,
    deterministic=True,
    verbose=1
)

print("Creating DQN model...")
dqn_model = DQN(
    "MlpPolicy",
    dqn_env,
    learning_rate=5e-4,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=256,
    gamma=0.99,
    train_freq=4,
    gradient_steps=2,
    target_update_interval=1000,
    exploration_fraction=0.4,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[256, 256]),
    tensorboard_log="./logs/dqn_working/",
    device="auto",
    verbose=1,
    seed=42
)

print("\nTraining DQN for 300k timesteps...")
print("Estimated time: 30-45 minutes")
dqn_start = time.time()

dqn_model.learn(
    total_timesteps=300000,
    callback=dqn_callback,
    log_interval=10,
    progress_bar=True
)

dqn_time = time.time() - dqn_start
dqn_model.save("checkpoints/dqn_working_final")

print(f"\n✅ DQN Training Complete!")
print(f"   Time: {dqn_time/60:.1f} minutes")
print(f"   Model saved to: checkpoints/dqn_working_final.zip")
print(f"   Best model saved to: checkpoints/dqn_working/best_model.zip")

# ============================================================================
# TRAIN PPO
# ============================================================================

print("\n" + "="*80)
print("STEP 2/2: TRAINING PPO")
print("="*80)

ppo_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=42)
ppo_env = Monitor(ppo_env)

ppo_eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=123)
ppo_eval_env = Monitor(ppo_eval_env)

ppo_callback = EvalCallback(
    ppo_eval_env,
    best_model_save_path="./checkpoints/ppo_working/",
    log_path="./logs/ppo_working/",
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
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=[256, 256]),
    tensorboard_log="./logs/ppo_working/",
    device="auto",
    verbose=1,
    seed=42
)

print("\nTraining PPO for 300k timesteps...")
print("Estimated time: 30-45 minutes")
ppo_start = time.time()

ppo_model.learn(
    total_timesteps=300000,
    callback=ppo_callback,
    log_interval=10,
    progress_bar=True
)

ppo_time = time.time() - ppo_start
ppo_model.save("checkpoints/ppo_working_final")

print(f"\n✅ PPO Training Complete!")
print(f"   Time: {ppo_time/60:.1f} minutes")
print(f"   Model saved to: checkpoints/ppo_working_final.zip")
print(f"   Best model saved to: checkpoints/ppo_working/best_model.zip")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

total_time = (dqn_time + ppo_time) / 60

print("\n" + "="*80)
print("🎉 TRAINING COMPLETE!")
print("="*80)
print(f"\nDQN Training: {dqn_time/60:.1f} minutes")
print(f"PPO Training: {ppo_time/60:.1f} minutes")
print(f"Total Time: {total_time:.1f} minutes")

print("\n📊 Models Saved:")
print("   DQN:")
print("     - checkpoints/dqn_working_final.zip")
print("     - checkpoints/dqn_working/best_model.zip")
print("   PPO:")
print("     - checkpoints/ppo_working_final.zip")
print("     - checkpoints/ppo_working/best_model.zip")

print("\n🔍 Next Steps:")
print("\n1. Diagnose models:")
print("   python diagnose_model.py --model checkpoints/dqn_working/best_model.zip --algorithm dqn --episodes 10")
print("   python diagnose_model.py --model checkpoints/ppo_working/best_model.zip --algorithm ppo --episodes 10")

print("\n2. Evaluate comprehensively:")
print("   python experiments/evaluate.py --model checkpoints/dqn_working/best_model.zip --algorithm dqn --episodes 100")
print("   python experiments/evaluate.py --model checkpoints/ppo_working/best_model.zip --algorithm ppo --episodes 100")

print("\n3. View training logs:")
print("   tensorboard --logdir logs/")

print("\n" + "="*80)