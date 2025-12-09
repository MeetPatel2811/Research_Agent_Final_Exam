#!/usr/bin/env python3
"""
Train DQN Agent

This script trains a DQN agent on the research environment.
It handles configuration loading, environment setup, training, and evaluation.

Usage:
    python experiments/train_dqn.py
    python experiments/train_dqn.py --config configs/dqn_config.yaml
    python experiments/train_dqn.py --timesteps 1000000 --eval-episodes 50
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environment.research_env import ResearchEnvironment
from rl.dqn_trainer import DQNTrainer
from utils.config import ProjectConfig
from utils.logger import get_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train DQN agent for research task"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dqn_config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total training timesteps (overrides config)"
    )
    
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=50,
        help="Number of evaluation episodes after training"
    )
    
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs/dqn",
        help="Directory for logs"
    )
    
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/dqn",
        help="Directory for checkpoints"
    )
    
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/dqn_final.zip",
        help="Path to save final model"
    )
    
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoint"
    )
    
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Verbosity level (0=quiet, 1=info, 2=debug)"
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Setup logger
    logger = get_logger("train_dqn", log_file=f"{args.log_dir}/train.log")
    logger.info("=" * 80)
    logger.info("DQN TRAINING SCRIPT")
    logger.info("=" * 80)
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    try:
        config = ProjectConfig.from_yaml(args.config)
    except FileNotFoundError:
        logger.warning(f"Config file not found, using defaults")
        config = ProjectConfig()
    
    # Override with command line arguments
    if args.timesteps is not None:
        config.training.total_timesteps = args.timesteps
        logger.info(f"Overriding timesteps to {args.timesteps}")
    
    logger.info(f"Configuration loaded:")
    logger.info(f"  Total timesteps: {config.training.total_timesteps:,}")
    logger.info(f"  Learning rate: {config.dqn.learning_rate}")
    logger.info(f"  Buffer size: {config.dqn.buffer_size:,}")
    logger.info(f"  Batch size: {config.dqn.batch_size}")
    logger.info(f"  Gamma: {config.dqn.gamma}")
    
    # Create environment
    logger.info("\nCreating environment...")
    env = ResearchEnvironment(
        num_sources=config.environment.num_sources,
        num_topics=config.environment.num_topics,
        max_steps=config.environment.max_steps,
        seed=config.training.seed
    )
    
    logger.info(f"Environment created:")
    logger.info(f"  Sources: {config.environment.num_sources}")
    logger.info(f"  Topics: {config.environment.num_topics}")
    logger.info(f"  Max steps: {config.environment.max_steps}")
    logger.info(f"  Action space: {env.action_space}")
    logger.info(f"  Observation space: {env.observation_space.shape}")
    
    # Create trainer
    logger.info("\nInitializing DQN trainer...")
    trainer = DQNTrainer(
        env=env,
        config=config,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
        verbose=args.verbose
    )
    
    # Resume from checkpoint if requested
    if args.resume:
        logger.info("Attempting to resume from checkpoint...")
        try:
            trainer.load(args.save_path)
            logger.info("Successfully loaded checkpoint")
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}")
            logger.info("Starting fresh training")
    
    # Train model
    logger.info("\n" + "=" * 80)
    logger.info("STARTING TRAINING")
    logger.info("=" * 80)
    
    training_stats = trainer.train(
        total_timesteps=config.training.total_timesteps,
        resume=args.resume
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Training time: {training_stats['training_time']/60:.2f} minutes")
    logger.info(f"Total timesteps: {training_stats['total_timesteps']:,}")
    
    # Save final model
    logger.info(f"\nSaving final model to {args.save_path}")
    trainer.save(args.save_path)
    
    # Evaluation
    logger.info("\n" + "=" * 80)
    logger.info("FINAL EVALUATION")
    logger.info("=" * 80)
    
    eval_results = trainer.evaluate(n_episodes=args.eval_episodes)
    
    logger.info(f"\nEvaluation Results ({args.eval_episodes} episodes):")
    logger.info(f"  Mean Reward: {eval_results['mean_reward']:.2f}")
    logger.info(f"  Std Reward: {eval_results['std_reward']:.2f}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Algorithm: DQN")
    print(f"Total Timesteps: {training_stats['total_timesteps']:,}")
    print(f"Training Time: {training_stats['training_time']/60:.1f} minutes")
    print(f"Final Mean Reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    print(f"Model saved to: {args.save_path}")
    print(f"Logs saved to: {args.log_dir}")
    print("=" * 80)
    
    logger.info("\nTraining script completed successfully!")


if __name__ == "__main__":
    main()