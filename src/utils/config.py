
"""Configuration management."""
from dataclasses import dataclass, field
from typing import Optional
import yaml

@dataclass
class EnvironmentConfig:
    num_sources: int = 100
    num_topics: int = 10
    max_steps: int = 50
    embedding_dim: int = 64

@dataclass
class DQNConfig:
    learning_rate: float = 1e-4
    buffer_size: int = 100000
    learning_starts: int = 1000
    batch_size: int = 64
    gamma: float = 0.99
    exploration_final_eps: float = 0.05

@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99

@dataclass
class TrainingConfig:
    total_timesteps: int = 500000
    eval_freq: int = 10000
    n_eval_episodes: int = 20
    device: str = "auto"
    seed: int = 42

@dataclass
class ProjectConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
