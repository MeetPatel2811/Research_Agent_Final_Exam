#!/usr/bin/env python3
"""Extract your actual results for the report."""

import json
import sys
from pathlib import Path

print("="*80)
print("EXTRACTING YOUR ACTUAL RESULTS")
print("="*80)

# Try to load your evaluation results
results = {}

# Check for DQN results
dqn_files = [
    "results/dqn_simple_eval.json",
    "results/dqn_final_eval.json",
    "results/dqn_evaluation.json"
]

for file in dqn_files:
    if Path(file).exists():
        with open(file) as f:
            results['dqn'] = json.load(f)
        print(f" Found DQN results: {file}")
        break

# Check for PPO results
ppo_files = [
    "results/ppo_simple_eval.json",
    "results/ppo_final_eval.json",
    "results/ppo_evaluation.json"
]

for file in ppo_files:
    if Path(file).exists():
        with open(file) as f:
            results['ppo'] = json.load(f)
        print(f" Found PPO results: {file}")
        break

# Display results
if 'dqn' in results:
    print("\n" + "="*80)
    print("DQN RESULTS")
    print("="*80)
    dqn = results['dqn']
    print(f"Mean Reward: {dqn['mean_reward']:.2f} ± {dqn['std_reward']:.2f}")
    print(f"Synthesis Quality: {dqn.get('mean_synthesis_quality', 'N/A')}")
    print(f"Sources Visited: {dqn.get('mean_sources_visited', 'N/A')}")
    print(f"Min Reward: {dqn.get('min_reward', 'N/A')}")
    print(f"Max Reward: {dqn.get('max_reward', 'N/A')}")
    print(f"Episodes: {dqn.get('n_episodes', 'N/A')}")

if 'ppo' in results:
    print("\n" + "="*80)
    print("PPO RESULTS")
    print("="*80)
    ppo = results['ppo']
    print(f"Mean Reward: {ppo['mean_reward']:.2f} ± {ppo['std_reward']:.2f}")
    print(f"Synthesis Quality: {ppo.get('mean_synthesis_quality', 'N/A')}")
    print(f"Sources Visited: {ppo.get('mean_sources_visited', 'N/A')}")
    print(f"Min Reward: {ppo.get('min_reward', 'N/A')}")
    print(f"Max Reward: {ppo.get('max_reward', 'N/A')}")
    print(f"Episodes: {ppo.get('n_episodes', 'N/A')}")

if 'dqn' in results and 'ppo' in results:
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    
    dqn_reward = results['dqn']['mean_reward']
    ppo_reward = results['ppo']['mean_reward']
    
    winner = "PPO" if ppo_reward > dqn_reward else "DQN"
    diff = abs(ppo_reward - dqn_reward)
    improvement_pct = (diff / abs(dqn_reward)) * 100 if dqn_reward != 0 else 0
    
    print(f"Winner: {winner}")
    print(f"Difference: {diff:.2f} reward points")
    print(f"Improvement: {improvement_pct:.1f}%")
    
    # Save for report
    report_data = {
        'dqn': {
            'mean_reward': f"{dqn_reward:.2f}",
            'std_reward': f"{results['dqn']['std_reward']:.2f}",
            'synthesis_quality': f"{results['dqn'].get('mean_synthesis_quality', 0):.3f}",
            'sources_visited': f"{results['dqn'].get('mean_sources_visited', 0):.1f}"
        },
        'ppo': {
            'mean_reward': f"{ppo_reward:.2f}",
            'std_reward': f"{results['ppo']['std_reward']:.2f}",
            'synthesis_quality': f"{results['ppo'].get('mean_synthesis_quality', 0):.3f}",
            'sources_visited': f"{results['ppo'].get('mean_sources_visited', 0):.1f}"
        },
        'comparison': {
            'winner': winner,
            'difference': f"{diff:.2f}",
            'improvement_percent': f"{improvement_pct:.1f}"
        }
    }
    
    with open("results/report_data.json", "w") as f:
        json.dump(report_data, f, indent=2)
    
    print("\n Saved summary to results/report_data.json")

print("\n" + "="*80)
print("Use these numbers in your technical report!")
print("="*80)