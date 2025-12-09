#!/usr/bin/env python3
"""
Train PPO Agent

This script trains a PPO agent on the research environment.

Usage:
    python experiments/train_ppo.py
    python experiments/train_ppo.py --config configs/ppo_config.yaml
    python experiments/train_ppo.py --timesteps 1000000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environment.research_env import ResearchEnvironment
from rl.ppo_trainer import PPOTrainer
from utils.config import ProjectConfig
from utils.logger import get_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train PPO agent")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ppo_config.yaml",
        help="Configuration file path"
    )
    
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total timesteps (overrides config)"
    )
    
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=50,
        help="Evaluation episodes"
    )
    
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs/ppo",
        help="Log directory"
    )
    
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/ppo",
        help="Checkpoint directory"
    )
    
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/ppo_final.zip",
        help="Final model save path"
    )
    
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint"
    )
    
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Verbosity level"
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    logger = get_logger("train_ppo", log_file=f"{args.log_dir}/train.log")
    logger.info("=" * 80)
    logger.info("PPO TRAINING SCRIPT")
    logger.info("=" * 80)
    
    # Load config
    logger.info(f"Loading config from {args.config}")
    try:
        config = ProjectConfig.from_yaml(args.config)
    except FileNotFoundError:
        logger.warning("Config not found, using defaults")
        config = ProjectConfig()
    
    if args.timesteps:
        config.training.total_timesteps = args.timesteps
    
    logger.info("Configuration:")
    logger.info(f"  Timesteps: {config.training.total_timesteps:,}")
    logger.info(f"  Learning rate: {config.ppo.learning_rate}")
    logger.info(f"  Rollout steps: {config.ppo.n_steps}")
    logger.info(f"  Batch size: {config.ppo.batch_size}")
    logger.info(f"  Epochs: {config.ppo.n_epochs}")
    
    # Create environment
    logger.info("\nCreating environment...")
    env = ResearchEnvironment(
        num_sources=config.environment.num_sources,
        num_topics=config.environment.num_topics,
        max_steps=config.environment.max_steps,
        seed=config.training.seed
    )
    
    logger.info("Environment created:")
    logger.info(f"  Sources: {config.environment.num_sources}")
    logger.info(f"  Topics: {config.environment.num_topics}")
    logger.info(f"  Action space: {env.action_space}")
    
    # Create trainer
    logger.info("\nInitializing PPO trainer...")
    trainer = PPOTrainer(
        env=env,
        config=config,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
        verbose=args.verbose
    )
    
    if args.resume:
        try:
            trainer.load(args.save_path)
            logger.info("Loaded checkpoint")
        except Exception as e:
            logger.warning(f"Could not load: {e}")
    
    # Train
    logger.info("\n" + "=" * 80)
    logger.info("STARTING TRAINING")
    logger.info("=" * 80)
    
    stats = trainer.train(total_timesteps=config.training.total_timesteps)
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Time: {stats['training_time']/60:.2f} minutes")
    
    # Save
    logger.info(f"\nSaving to {args.save_path}")
    trainer.save(args.save_path)
    
    # Evaluate
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION")
    logger.info("=" * 80)
    
    results = trainer.evaluate(n_episodes=args.eval_episodes)
    
    logger.info(f"\nResults ({args.eval_episodes} episodes):")
    logger.info(f"  Mean: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    
    # Summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Algorithm: PPO")
    print(f"Timesteps: {stats['total_timesteps']:,}")
    print(f"Time: {stats['training_time']/60:.1f} minutes")
    print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Model: {args.save_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()