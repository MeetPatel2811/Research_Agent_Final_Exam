"""
PPO (Proximal Policy Optimization) Trainer

This module implements training functionality for PPO agents. PPO is a
policy gradient method that uses a clipped surrogate objective for stable
and efficient training.

Reference: Schulman et al. (2017) "Proximal Policy Optimization Algorithms"
"""

from typing import Optional, Dict, Any
import numpy as np
from pathlib import Path
import time

from stable_baselines3 import PPO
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


class PPOTrainingCallback(BaseCallback):
    """
    Custom callback for PPO training progress tracking.
    
    Tracks episode-level metrics and can implement custom behaviors
    like adaptive learning rate or early stopping.
    """
    
    def __init__(
        self,
        metrics_tracker: MetricsTracker,
        log_freq: int = 100,
        verbose: int = 0
    ):
        """
        Initialize PPO training callback.
        
        Args:
            metrics_tracker: Metrics tracker instance
            log_freq: Logging frequency in episodes
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.metrics_tracker = metrics_tracker
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        
        # PPO-specific tracking
        self.policy_losses = []
        self.value_losses = []
        self.entropy_losses = []
    
    def _on_step(self) -> bool:
        """
        Called after each environment step.
        
        Returns:
            True to continue training
        """
        # Accumulate rewards
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1
        
        # Check for episode end
        if self.locals['dones'][0]:
            # Store episode metrics
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            
            # Update metrics tracker
            self.metrics_tracker.add_episode(
                reward=self.current_episode_reward,
                length=self.current_episode_length
            )
            
            # Reset episode counters
            self.current_episode_reward = 0.0
            self.current_episode_length = 0
            
            # Periodic logging
            if len(self.episode_rewards) % self.log_freq == 0:
                recent = self.episode_rewards[-self.log_freq:]
                mean_reward = np.mean(recent)
                if self.verbose > 0:
                    print(f"Episodes: {len(self.episode_rewards)}, "
                          f"Mean Reward (last {self.log_freq}): {mean_reward:.2f}")
        
        return True
    
    def _on_rollout_end(self) -> None:
        """
        Called at the end of each rollout (data collection phase).
        
        This is PPO-specific and tracks training losses.
        """
        # Try to extract loss info from logger
        if hasattr(self.model, 'logger') and self.model.logger is not None:
            logger = self.model.logger
            
            # Track losses if available
            if 'train/policy_loss' in logger.name_to_value:
                self.policy_losses.append(logger.name_to_value['train/policy_loss'])
            if 'train/value_loss' in logger.name_to_value:
                self.value_losses.append(logger.name_to_value['train/value_loss'])
            if 'train/entropy_loss' in logger.name_to_value:
                self.entropy_losses.append(logger.name_to_value['train/entropy_loss'])


class PPOTrainer:
    """
    Trainer class for PPO algorithm.
    
    PPO is generally more sample efficient than DQN and handles continuous
    action spaces better, though our environment uses discrete actions.
    
    Key Features:
    - Clipped surrogate objective for stability
    - Generalized Advantage Estimation (GAE)
    - Multiple epochs of mini-batch updates
    - Entropy regularization
    
    Example:
        ```python
        config = ProjectConfig.from_yaml('config.yaml')
        env = ResearchEnvironment(...)
        
        trainer = PPOTrainer(env, config)
        trainer.train(total_timesteps=500000)
        results = trainer.evaluate(n_episodes=100)
        ```
    """
    
    def __init__(
        self,
        env,
        config: ProjectConfig,
        log_dir: str = "logs/ppo",
        checkpoint_dir: str = "checkpoints/ppo",
        verbose: int = 1
    ):
        """
        Initialize PPO trainer.
        
        Args:
            env: Gymnasium environment
            config: Project configuration
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
            verbose: Verbosity level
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
            "PPOTrainer",
            log_file=str(self.log_dir / "training.log")
        )
        
        # Wrap environment with Monitor
        self.env = Monitor(env)
        
        # Create separate evaluation environment
        self.eval_env = Monitor(env.__class__(
            num_sources=config.environment.num_sources,
            num_topics=config.environment.num_topics,
            max_steps=config.environment.max_steps,
            seed=config.training.seed + 1
        ))
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        # Model placeholder
        self.model: Optional[PPO] = None
        
        # Training state
        self.total_timesteps_trained = 0
        self.training_start_time = None
        
        self.logger.info("PPO Trainer initialized")
        self.logger.info(f"Log directory: {self.log_dir}")
        self.logger.info(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def _create_model(self) -> PPO:
        """
        Create PPO model with configuration.
        
        Returns:
            Configured PPO model
        """
        self.logger.info("Creating PPO model...")
        
        ppo_config = self.config.ppo
        training_config = self.config.training
        
        # Create PPO model
        model = PPO(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=ppo_config.learning_rate,
            n_steps=ppo_config.n_steps,
            batch_size=ppo_config.batch_size,
            n_epochs=ppo_config.n_epochs,
            gamma=ppo_config.gamma,
            gae_lambda=ppo_config.gae_lambda,
            clip_range=ppo_config.clip_range,
            clip_range_vf=ppo_config.clip_range_vf,
            ent_coef=ppo_config.ent_coef,
            vf_coef=ppo_config.vf_coef,
            max_grad_norm=ppo_config.max_grad_norm,
            policy_kwargs=dict(
                net_arch=[256, 256]  # Shared network for actor-critic
            ),
            tensorboard_log=str(self.log_dir),
            device=training_config.device,
            verbose=self.verbose,
            seed=training_config.seed
        )
        
        self.logger.info("PPO model created successfully")
        self.logger.info(f"Policy network: [256, 256] (shared actor-critic)")
        self.logger.info(f"Learning rate: {ppo_config.learning_rate}")
        self.logger.info(f"Rollout steps: {ppo_config.n_steps}")
        self.logger.info(f"Mini-batch size: {ppo_config.batch_size}")
        self.logger.info(f"Optimization epochs: {ppo_config.n_epochs}")
        
        return model
    
    def _create_callbacks(self) -> CallbackList:
        """
        Create training callbacks for PPO.
        
        Returns:
            Callback list
        """
        callbacks = []
        
        # Custom PPO callback
        ppo_callback = PPOTrainingCallback(
            metrics_tracker=self.metrics_tracker,
            log_freq=self.config.training.log_interval,
            verbose=self.verbose
        )
        callbacks.append(ppo_callback)
        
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
            name_prefix="ppo_checkpoint",
            save_replay_buffer=False,  # PPO doesn't use replay buffer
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
        Train the PPO agent.
        
        Args:
            total_timesteps: Total timesteps to train
            resume: Resume from existing model
            reset_num_timesteps: Reset timestep counter
            
        Returns:
            Training statistics dictionary
        """
        if total_timesteps is None:
            total_timesteps = self.config.training.total_timesteps
        
        self.logger.info("=" * 70)
        self.logger.info("STARTING PPO TRAINING")
        self.logger.info("=" * 70)
        self.logger.info(f"Total timesteps: {total_timesteps:,}")
        self.logger.info(f"Evaluation frequency: {self.config.training.eval_freq:,}")
        self.logger.info(f"Checkpoint frequency: {self.config.training.save_freq:,}")
        
        # Create or resume model
        if resume and self.model is not None:
            self.logger.info("Resuming training from existing model")
        else:
            self.model = self._create_model()
        
        # Setup callbacks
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
            self.logger.info(f"Total timesteps: {self.total_timesteps_trained:,}")
            
            # Final statistics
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
        Evaluate trained PPO model.
        
        Args:
            n_episodes: Number of evaluation episodes
            deterministic: Use deterministic policy
            
        Returns:
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("No model to evaluate. Train or load first.")
        
        self.logger.info(f"Evaluating on {n_episodes} episodes...")
        
        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=n_episodes,
            deterministic=deterministic
        )
        
        self.logger.info(f"Evaluation results:")
        self.logger.info(f"  Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
        
        return {
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'n_episodes': n_episodes
        }
    
    def save(self, path: str) -> None:
        """
        Save trained model and metrics.
        
        Args:
            path: Save path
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
            path: Model path
        """
        self.logger.info(f"Loading model from {path}")
        self.model = PPO.load(path, env=self.env)
        self.logger.info("Model loaded successfully")
        
        # Load metrics if available
        metrics_path = Path(path).parent / f"{Path(path).stem}_metrics.json"
        if metrics_path.exists():
            self.metrics_tracker.load(str(metrics_path))
            self.logger.info(f"Metrics loaded from {metrics_path}")
    
    def get_model(self) -> PPO:
        """Get the trained model."""
        if self.model is None:
            raise ValueError("No model available")
        return self.model