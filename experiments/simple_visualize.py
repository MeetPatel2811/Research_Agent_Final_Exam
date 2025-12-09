"""Simple visualization without TensorBoard dependency."""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load evaluation results
with open('results/dqn_evaluation.json') as f:
    dqn = json.load(f)

with open('results/ppo_evaluation.json') as f:
    ppo = json.load(f)

# Create figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Research Agent RL - Results', fontsize=16, fontweight='bold')

# 1. Mean Reward Comparison
ax = axes[0, 0]
algorithms = ['DQN', 'PPO']
means = [dqn['mean_reward'], ppo['mean_reward']]
stds = [dqn['std_reward'], ppo['std_reward']]

bars = ax.bar(algorithms, means, yerr=stds, 
               color=['#3498db', '#2ecc71'], alpha=0.7, capsize=10, width=0.6)
ax.set_ylabel('Mean Reward')
ax.set_title('Final Performance Comparison')
ax.grid(True, alpha=0.3, axis='y')

for bar, mean, std in zip(bars, means, stds):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{mean:.2f}±{std:.2f}',
            ha='center', va='bottom', fontweight='bold')

# 2. Reward Distribution
ax = axes[0, 1]
ax.hist([dqn['episode_rewards'], ppo['episode_rewards']],
        bins=30, label=['DQN', 'PPO'], alpha=0.7,
        color=['#3498db', '#2ecc71'])
ax.set_xlabel('Episode Reward')
ax.set_ylabel('Frequency')
ax.set_title('Reward Distribution')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# 3. Episode Rewards Over Time
ax = axes[1, 0]
ax.plot(dqn['episode_rewards'], label='DQN', alpha=0.7, color='#3498db')
ax.plot(ppo['episode_rewards'], label='PPO', alpha=0.7, color='#2ecc71')
ax.set_xlabel('Episode')
ax.set_ylabel('Reward')
ax.set_title('Episode Rewards')
ax.legend()
ax.grid(True, alpha=0.3)

# 4. Statistics Summary
ax = axes[1, 1]
metrics = ['Mean\nReward', 'Min\nReward', 'Max\nReward']
dqn_vals = [dqn['mean_reward'], dqn['min_reward'], dqn['max_reward']]
ppo_vals = [ppo['mean_reward'], ppo['min_reward'], ppo['max_reward']]

x = np.arange(len(metrics))
width = 0.35

ax.bar(x - width/2, dqn_vals, width, label='DQN', color='#3498db', alpha=0.7)
ax.bar(x + width/2, ppo_vals, width, label='PPO', color='#2ecc71', alpha=0.7)

ax.set_ylabel('Reward')
ax.set_title('Performance Metrics')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/comparison_plot.png', dpi=300, bbox_inches='tight')
print("✅ Saved to results/comparison_plot.png")
plt.show()