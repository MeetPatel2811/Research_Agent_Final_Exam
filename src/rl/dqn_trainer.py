"""
DQN (Deep Q-Network) Trainer

This module implements training functionality for DQN agents in the research
environment. It includes experience replay, target networks, and epsilon-greedy
exploration.

Reference: Mnih et al. (2015) "Human-level control through deep reinforcement learning"
"""

from typing import Optional, Dict, Any
import numpy as np
from pathlib import Path
import time

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CheckpointCallback,
    CallbackList
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

from ..utils.logger import get_logger
from ..utils.metrics import MetricsTracker
from ..utils.config import ProjectConfig


class TrainingCallback(BaseCallback):
    """
    Custom callback for tracking training progress.
    
    This callback logs additional metrics during training and can be used
    to implement custom behaviors like early stopping or learning rate scheduling.
    """
    
    def __init__(
        self,
        metrics_tracker: MetricsTracker,
        log_freq: int = 100,
        verbose: int = 0
    ):
        """
        Initialize training callback.
        
        Args:
            metrics_tracker: Metrics tracker instance
            log_freq: Frequency of logging (in steps)
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.metrics_tracker = metrics_tracker
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
    
    def _on_step(self) -> bool:
        """
        Called after each step in the environment.
        
        Returns:
            True to continue training, False to stop
        """
        # Accumulate episode statistics
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1
        
        # Check if episode is done
        if self.locals['dones'][0]:
            # Record episode
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            
            # Add to metrics tracker
            self.metrics_tracker.add_episode(
                reward=self.current_episode_reward,
                length=self.current_episode_length
            )
            
            # Reset counters
            self.current_episode_reward = 0.0
            self.current_episode_length = 0
            
            # Log if needed
            if len(self.episode_rewards) % self.log_freq == 0:
                recent_rewards = self.episode_rewards[-self.log_freq:]
                mean_reward = np.mean(recent_rewards)
                if self.verbose > 0:
                    print(f"Episodes: {len(self.episode_rewards)}, "
                          f"Mean Reward (last {self.log_freq}): {mean_reward:.2f}")
        
        return True  # Continue training


class DQNTrainer:
    """
    Trainer class for DQN algorithm.
    
    This class handles:
    - Model creation and configuration
    - Training with callbacks
    - Evaluation and checkpointing
    - Metrics tracking and logging
    """
    
    def __init__(
        self,
        env,
        config: ProjectConfig,
        log_dir: str = "logs/dqn",
        checkpoint_dir: str = "checkpoints/dqn",
        verbose: int = 1
    ):
        """
        Initialize DQN trainer.
        
        Args:
            env: Gymnasium environment
            config: Project configuration
            log_dir: Directory for logs
            checkpoint_dir: Directory for model checkpoints
            verbose: Verbosity level (0=none, 1=info, 2=debug)
        """
        self.config = config
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.verbose = verbose
        
        # Create directories
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logger
        self.logger = get_logger(
            "DQNTrainer",
            log_file=str(self.log_dir / "training.log")
        )
        
        # Wrap environment
        self.env = Monitor(env)
        
        # Create evaluation environment
        self.eval_env = Monitor(env.__class__(
            num_sources=getattr(config.environment, 'num_sources', 50),
            num_topics=config.environment.num_topics,
            max_steps=getattr(config.environment, 'max_steps', 30),
            seed=config.training.seed + 1
        ))
        
        # Metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        # Model (will be created in _create_model)
        self.model: Optional[DQN] = None
        
        # Training state
        self.total_timesteps_trained = 0
        self.training_start_time = None
        
        self.logger.info("DQN Trainer initialized")
        self.logger.info(f"Log directory: {self.log_dir}")
        self.logger.info(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def _create_model(self) -> DQN:
        """
        Create DQN model with configuration.
        
        Returns:
            Configured DQN model
        """
        self.logger.info("Creating DQN model...")
        
        # Extract config
        dqn_config = self.config.dqn
        training_config = self.config.training
        
        # Create model
        model = DQN(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=dqn_config.learning_rate,
            buffer_size=dqn_config.buffer_size,
            learning_starts=dqn_config.learning_starts,
            batch_size=dqn_config.batch_size,
            gamma=dqn_config.gamma,
            train_freq=dqn_config.train_freq,
            gradient_steps=dqn_config.gradient_steps,
            target_update_interval=dqn_config.target_update_interval,
            exploration_fraction=dqn_config.exploration_fraction,
            exploration_initial_eps=dqn_config.exploration_initial_eps,
            exploration_final_eps=dqn_config.exploration_final_eps,
            policy_kwargs=dict(net_arch=[128, 128]),
            tensorboard_log=str(self.log_dir),
            device=training_config.device,
            verbose=self.verbose,
            seed=training_config.seed
        )
        
        self.logger.info("DQN model created successfully")
        self.logger.info(f"Network architecture: [128, 128]")
        self.logger.info(f"Learning rate: {dqn_config.learning_rate}")
        self.logger.info(f"Buffer size: {dqn_config.buffer_size}")
        
        return model
    
    def _create_callbacks(self) -> CallbackList:
        """
        Create training callbacks.
        
        Returns:
            List of callbacks
        """
        callbacks = []
        
        # Custom training callback
        training_callback = TrainingCallback(
            metrics_tracker=self.metrics_tracker,
            log_freq=self.config.training.log_interval,
            verbose=self.verbose
        )
        callbacks.append(training_callback)
        
        # Evaluation callback
        eval_callback = EvalCallback(
            self.eval_env,
            best_model_save_path=str(self.checkpoint_dir / "best"),
            log_path=str(self.log_dir),
            eval_freq=self.config.training.eval_freq,
            n_eval_episodes=self.config.training.n_eval_episodes,
            deterministic=True,
            render=False,
            verbose=self.verbose
        )
        callbacks.append(eval_callback)
        
        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config.training.save_freq,
            save_path=str(self.checkpoint_dir),
            name_prefix="dqn_checkpoint",
            save_replay_buffer=True,
            save_vecnormalize=True,
            verbose=self.verbose
        )
        callbacks.append(checkpoint_callback)
        
        return CallbackList(callbacks)
    
    def train(
        self,
        total_timesteps: Optional[int] = None,
        resume: bool = False,
        reset_num_timesteps: bool = True
    ) -> Dict[str, Any]:
        """
        Train the DQN agent.
        
        Args:
            total_timesteps: Total timesteps to train (uses config if None)
            resume: Whether to resume from existing model
            reset_num_timesteps: Whether to reset timestep counter
            
        Returns:
            Dictionary with training statistics
        """
        if total_timesteps is None:
            total_timesteps = self.config.training.total_timesteps
        
        self.logger.info("=" * 70)
        self.logger.info("STARTING DQN TRAINING")
        self.logger.info("=" * 70)
        self.logger.info(f"Total timesteps: {total_timesteps:,}")
        self.logger.info(f"Evaluation frequency: {self.config.training.eval_freq:,}")
        self.logger.info(f"Checkpoint frequency: {self.config.training.save_freq:,}")
        
        # Create or load model
        if resume and self.model is not None:
            self.logger.info("Resuming training from existing model")
        else:
            self.model = self._create_model()
        
        # Create callbacks
        callbacks = self._create_callbacks()
        
        # Start training
        self.training_start_time = time.time()
        
        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                log_interval=self.config.training.log_interval,
                reset_num_timesteps=reset_num_timesteps,
                progress_bar=True
            )
            
            training_time = time.time() - self.training_start_time
            self.total_timesteps_trained += total_timesteps
            
            self.logger.info("=" * 70)
            self.logger.info("TRAINING COMPLETED")
            self.logger.info("=" * 70)
            self.logger.info(f"Training time: {training_time/60:.2f} minutes")
            self.logger.info(f"Total timesteps trained: {self.total_timesteps_trained:,}")
            
            # Get final statistics
            stats = self.metrics_tracker.get_episode_stats()
            self.logger.info(f"Final mean reward: {stats.get('mean_reward', 0):.2f}")
            self.logger.info(f"Final std reward: {stats.get('std_reward', 0):.2f}")
            
            return {
                'training_time': training_time,
                'total_timesteps': self.total_timesteps_trained,
                'final_stats': stats
            }
            
        except KeyboardInterrupt:
            self.logger.warning("Training interrupted by user")
            training_time = time.time() - self.training_start_time
            return {
                'training_time': training_time,
                'total_timesteps': self.total_timesteps_trained,
                'interrupted': True
            }
    
    def evaluate(
        self,
        n_episodes: int = 100,
        deterministic: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate trained model.
        
        Args:
            n_episodes: Number of episodes for evaluation
            deterministic: Use deterministic policy
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("No model to evaluate. Train or load a model first.")
        
        self.logger.info(f"Evaluating model on {n_episodes} episodes...")
        
        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=n_episodes,
            deterministic=deterministic,
            return_episode_rewards=False
        )
        
        self.logger.info(f"Evaluation complete:")
        self.logger.info(f"  Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
        
        return {
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'n_episodes': n_episodes
        }
    
    def save(self, path: str) -> None:
        """
        Save trained model.
        
        Args:
            path: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(str(save_path))
        self.logger.info(f"Model saved to {save_path}")
        
        # Save metrics
        metrics_path = save_path.parent / f"{save_path.stem}_metrics.json"
        self.metrics_tracker.save(str(metrics_path))
        self.logger.info(f"Metrics saved to {metrics_path}")
    
    def load(self, path: str) -> None:
        """
        Load trained model.
        
        Args:
            path: Path to model file
        """
        self.logger.info(f"Loading model from {path}")
        self.model = DQN.load(path, env=self.env)
        self.logger.info("Model loaded successfully")
        
        # Try to load metrics
        metrics_path = Path(path).parent / f"{Path(path).stem}_metrics.json"
        if metrics_path.exists():
            self.metrics_tracker.load(str(metrics_path))
            self.logger.info(f"Metrics loaded from {metrics_path}")
    
    def get_model(self) -> DQN:
        """
        Get the trained model.
        
        Returns:
            DQN model
        """
        if self.model is None:
            raise ValueError("No model available")
        return self.model