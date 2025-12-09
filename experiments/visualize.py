#!/usr/bin/env python3
"""
Visualization Script

Creates comprehensive visualizations of training results.
FIXED: Handles PosixPath issues with TensorBoard
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing import event_accumulator
import glob
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def load_tensorboard_data(logdir, tag):
    """
    Load data from TensorBoard logs.
    
    Args:
        logdir: Log directory (string or Path)
        tag: Metric tag to load
        
    Returns:
        Tuple of (steps, values)
    """
    # FIXED: Convert Path to string
    logdir = str(logdir)
    
    event_files = glob.glob(f"{logdir}/*/events.out.tfevents.*")
    if not event_files:
        print(f"Warning: No event files found in {logdir}")
        return None, None
    
    # FIXED: Use string path for EventAccumulator
    event_dir = str(Path(event_files[0]).parent)
    ea = event_accumulator.EventAccumulator(event_dir)
    
    try:
        ea.Reload()
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        return steps, values
    except KeyError:
        print(f"Warning: Tag '{tag}' not found in {logdir}")
        return None, None
    except Exception as e:
        print(f"Warning: Error loading {logdir}: {e}")
        return None, None


def plot_learning_curves(dqn_logdir, ppo_logdir, output_path):
    """Plot learning curves for DQN and PPO."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Learning Curves', fontsize=16, fontweight='bold')
    
    # Reward curves
    ax = axes[0, 0]
    dqn_steps, dqn_rewards = load_tensorboard_data(dqn_logdir, "rollout/ep_rew_mean")
    ppo_steps, ppo_rewards = load_tensorboard_data(ppo_logdir, "rollout/ep_rew_mean")
    
    if dqn_steps:
        ax.plot(dqn_steps, dqn_rewards, label='DQN', linewidth=2, alpha=0.8, color='#3498db')
    if ppo_steps:
        ax.plot(ppo_steps, ppo_rewards, label='PPO', linewidth=2, alpha=0.8, color='#2ecc71')
    
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Mean Episode Reward')
    ax.set_title('Episode Reward Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Episode length
    ax = axes[0, 1]
    dqn_steps, dqn_lengths = load_tensorboard_data(dqn_logdir, "rollout/ep_len_mean")
    ppo_steps, ppo_lengths = load_tensorboard_data(ppo_logdir, "rollout/ep_len_mean")
    
    if dqn_steps:
        ax.plot(dqn_steps, dqn_lengths, label='DQN', linewidth=2, alpha=0.8, color='#3498db')
    if ppo_steps:
        ax.plot(ppo_steps, ppo_lengths, label='PPO', linewidth=2, alpha=0.8, color='#2ecc71')
    
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Mean Episode Length')
    ax.set_title('Episode Length Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Smoothed reward (moving average)
    ax = axes[1, 0]
    if dqn_rewards and len(dqn_rewards) > 50:
        window = min(50, len(dqn_rewards) // 10)
        dqn_smooth = np.convolve(dqn_rewards, np.ones(window)/window, mode='valid')
        ax.plot(dqn_steps[:len(dqn_smooth)], dqn_smooth, 
                label='DQN (smoothed)', linewidth=2, color='#3498db')
    
    if ppo_rewards and len(ppo_rewards) > 50:
        window = min(50, len(ppo_rewards) // 10)
        ppo_smooth = np.convolve(ppo_rewards, np.ones(window)/window, mode='valid')
        ax.plot(ppo_steps[:len(ppo_smooth)], ppo_smooth,
                label='PPO (smoothed)', linewidth=2, color='#2ecc71')
    
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Smoothed Mean Reward')
    ax.set_title('Smoothed Learning Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Learning rate over time
    ax = axes[1, 1]
    dqn_steps, dqn_lr = load_tensorboard_data(dqn_logdir, "train/learning_rate")
    ppo_steps, ppo_lr = load_tensorboard_data(ppo_logdir, "train/learning_rate")
    
    if dqn_lr:
        ax.plot(dqn_steps, dqn_lr, label='DQN', linewidth=2, alpha=0.8, color='#3498db')
    if ppo_lr:
        ax.plot(ppo_steps, ppo_lr, label='PPO', linewidth=2, alpha=0.8, color='#2ecc71')
    
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.legend()
    ax.grid(True, alpha=0.3)
    if dqn_lr or ppo_lr:
        ax.set_yscale('log')
    
    plt.tight_layout()
    
    # FIXED: Convert Path to string for savefig
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    print(f"Saved learning curves to {output_path}")
    plt.close()


def plot_comparison(dqn_results_path, ppo_results_path, output_path):
    """Plot comparison between DQN and PPO."""
    # Load results
    try:
        with open(dqn_results_path) as f:
            dqn_results = json.load(f)
        with open(ppo_results_path) as f:
            ppo_results = json.load(f)
    except FileNotFoundError as e:
        print(f"Error: Could not find results file: {e}")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('DQN vs PPO Comparison', fontsize=16, fontweight='bold')
    
    # Mean reward comparison
    ax = axes[0, 0]
    algorithms = ['DQN', 'PPO']
    means = [dqn_results['mean_reward'], ppo_results['mean_reward']]
    stds = [dqn_results['std_reward'], ppo_results['std_reward']]
    
    bars = ax.bar(algorithms, means, yerr=stds, 
                   color=['#3498db', '#2ecc71'], alpha=0.7, capsize=10)
    ax.set_ylabel('Mean Reward')
    ax.set_title('Final Performance Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.2f}±{std:.2f}',
                ha='center', va='bottom', fontweight='bold')
    
    # Synthesis quality
    ax = axes[0, 1]
    if 'mean_synthesis_quality' in dqn_results:
        synth_means = [dqn_results['mean_synthesis_quality'], 
                       ppo_results['mean_synthesis_quality']]
        synth_stds = [dqn_results['std_synthesis_quality'],
                      ppo_results['std_synthesis_quality']]
        
        bars = ax.bar(algorithms, synth_means, yerr=synth_stds,
                       color=['#3498db', '#2ecc71'], alpha=0.7, capsize=10)
        ax.set_ylabel('Synthesis Quality')
        ax.set_title('Information Synthesis Quality')
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, mean, std in zip(bars, synth_means, synth_stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{mean:.3f}±{std:.3f}',
                    ha='center', va='bottom', fontweight='bold')
    
    # Reward distribution
    ax = axes[1, 0]
    if 'episode_rewards' in dqn_results and 'episode_rewards' in ppo_results:
        ax.hist([dqn_results['episode_rewards'], ppo_results['episode_rewards']],
                bins=30, label=['DQN', 'PPO'], alpha=0.7,
                color=['#3498db', '#2ecc71'])
        ax.set_xlabel('Episode Reward')
        ax.set_ylabel('Frequency')
        ax.set_title('Reward Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    # Efficiency metrics
    ax = axes[1, 1]
    if 'stability' in dqn_results and 'learning_efficiency' in dqn_results:
        metrics = ['Stability', 'Learning\nEfficiency']
        dqn_metrics = [dqn_results['stability'], dqn_results['learning_efficiency']]
        ppo_metrics = [ppo_results['stability'], ppo_results['learning_efficiency']]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax.bar(x - width/2, dqn_metrics, width, label='DQN',
               color='#3498db', alpha=0.7)
        ax.bar(x + width/2, ppo_metrics, width, label='PPO',
               color='#2ecc71', alpha=0.7)
        
        ax.set_ylabel('Score')
        ax.set_title('Performance Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # FIXED: Convert Path to string
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot to {output_path}")
    plt.close()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Visualize training results")
    
    parser.add_argument(
        "--dqn-logdir",
        type=str,
        default="logs/dqn",
        help="DQN log directory"
    )
    
    parser.add_argument(
        "--ppo-logdir",
        type=str,
        default="logs/ppo",
        help="PPO log directory"
    )
    
    parser.add_argument(
        "--dqn-results",
        type=str,
        default="results/dqn_evaluation.json",
        help="DQN evaluation results"
    )
    
    parser.add_argument(
        "--ppo-results",
        type=str,
        default="results/ppo_evaluation.json",
        help="PPO evaluation results"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for plots"
    )
    
    return parser.parse_args()


def main():
    """Main visualization function."""
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    # Plot learning curves
    print("\n1. Generating learning curves...")
    plot_learning_curves(
        args.dqn_logdir,
        args.ppo_logdir,
        output_dir / "learning_curves.png"
    )
    
    # Plot comparisons (if evaluation results exist)
    if Path(args.dqn_results).exists() and Path(args.ppo_results).exists():
        print("\n2. Generating comparison plots...")
        plot_comparison(
            args.dqn_results,
            args.ppo_results,
            output_dir / "algorithm_comparison.png"
        )
    else:
        print("\n2. Skipping comparison (evaluation results not found)")
        print(f"   Run evaluate.py first to generate results")
    
    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"\nPlots saved to: {output_dir}")
    print(f"  - learning_curves.png")
    if Path(args.dqn_results).exists():
        print(f"  - algorithm_comparison.png")


if __name__ == "__main__":
    main()