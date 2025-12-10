#!/usr/bin/env python3
"""Compare simple environment models."""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
print("Loading evaluation results...")
with open('results/dqn_simple_eval.json') as f:
    dqn = json.load(f)

with open('results/ppo_simple_eval.json') as f:
    ppo = json.load(f)

# Create comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('DQN vs PPO - Simple Environment', fontsize=16, fontweight='bold')

# 1. Mean Rewards
ax = axes[0, 0]
algorithms = ['DQN', 'PPO']
means = [dqn['mean_reward'], ppo['mean_reward']]
stds = [dqn['std_reward'], ppo['std_reward']]
colors = ['#3498db', '#2ecc71']

bars = ax.bar(algorithms, means, yerr=stds, color=colors, alpha=0.7, capsize=10, width=0.6)
ax.set_ylabel('Mean Reward')
ax.set_title('Final Performance Comparison')
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)

for bar, mean, std in zip(bars, means, stds):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{mean:.1f}±{std:.1f}',
            ha='center', va='bottom' if height > 0 else 'top', fontweight='bold')

# 2. Synthesis Quality
ax = axes[0, 1]
qualities = [dqn['mean_synthesis_quality'], ppo['mean_synthesis_quality']]
quality_stds = [dqn['std_synthesis_quality'], ppo['std_synthesis_quality']]

bars = ax.bar(algorithms, qualities, yerr=quality_stds, color=colors, alpha=0.7, capsize=10)
ax.set_ylabel('Synthesis Quality')
ax.set_title('Information Synthesis Quality')
ax.grid(True, alpha=0.3, axis='y')

for bar, q, std in zip(bars, qualities, quality_stds):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{q:.3f}±{std:.3f}',
            ha='center', va='bottom', fontweight='bold')

# 3. Sources Visited
ax = axes[1, 0]
sources = [dqn['mean_sources_visited'], ppo['mean_sources_visited']]
sources_stds = [dqn['std_sources_visited'], ppo['std_sources_visited']]

bars = ax.bar(algorithms, sources, yerr=sources_stds, color=colors, alpha=0.7, capsize=10)
ax.set_ylabel('Sources Visited')
ax.set_title('Exploration Behavior')
ax.grid(True, alpha=0.3, axis='y')

for bar, s, std in zip(bars, sources, sources_stds):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{s:.1f}±{std:.1f}',
            ha='center', va='bottom', fontweight='bold')

# 4. Reward Distribution
ax = axes[1, 1]
ax.hist([dqn['episode_rewards'], ppo['episode_rewards']],
        bins=30, label=['DQN', 'PPO'], alpha=0.7, color=colors)
ax.set_xlabel('Episode Reward')
ax.set_ylabel('Frequency')
ax.set_title('Reward Distribution')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.5)

plt.tight_layout()
plt.savefig('results/simple_env_comparison.png', dpi=300, bbox_inches='tight')
print(" Saved to results/simple_env_comparison.png")
plt.show()

# Print summary
print("\n" + "="*70)
print("COMPARISON SUMMARY")
print("="*70)
print(f"\nDQN: {dqn['mean_reward']:.2f} ± {dqn['std_reward']:.2f}")
print(f"PPO: {ppo['mean_reward']:.2f} ± {ppo['std_reward']:.2f}")

if dqn['mean_reward'] > 0 and ppo['mean_reward'] > 0:
    print("\n BOTH ALGORITHMS ACHIEVED POSITIVE REWARDS!")
    winner = "PPO" if ppo['mean_reward'] > dqn['mean_reward'] else "DQN"
    diff = abs(ppo['mean_reward'] - dqn['mean_reward'])
    print(f"Winner: {winner} (by {diff:.2f} points)")
else:
    print("\n Check if both models trained successfully")

print("="*70)