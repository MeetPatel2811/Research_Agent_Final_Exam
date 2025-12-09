# Research Agent with Reinforcement Learning

## 🎯 Project Overview

This project implements an **Adaptive Research Agent** that uses reinforcement learning to learn optimal information gathering and synthesis strategies. The agent improves through experience, demonstrating clear learning curves across two RL approaches: **DQN (Deep Q-Network)** and **PPO (Proximal Policy Optimization)**.

### Key Features

- ✨ **Dual RL Implementation**: Both value-based (DQN) and policy gradient (PPO) methods
- 🤖 **Intelligent Research Agent**: Learns to select, evaluate, and synthesize information sources
- 📊 **Comprehensive Metrics**: Detailed tracking and visualization of learning progress
- 🏗️ **Production-Ready Architecture**: Modular, well-documented, and extensible design
- 🧪 **Complete Testing Suite**: Unit tests for all major components
- 📈 **Rich Visualizations**: Learning curves, performance comparisons, and agent behavior analysis

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/research-agent-rl.git
cd research-agent-rl

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Install development dependencies
pip install -e ".[dev]"
```

### Basic Usage

```bash
# Train DQN agent
python experiments/train_dqn.py

# Train PPO agent
python experiments/train_ppo.py

# Evaluate trained agent
python experiments/evaluate.py --model-path checkpoints/dqn_final.zip

# Visualize results
python experiments/visualize.py
```

---

## 📁 Project Structure

```
research-agent-rl/
│
├── src/                          # Source code
│   ├── agents/                   # Agent implementations
│   │   ├── base_agent.py        # Abstract base agent
│   │   ├── research_agent.py    # Research agent implementation
│   │   └── memory.py            # Memory systems
│   │
│   ├── environment/              # RL environment
│   │   ├── research_env.py      # Gymnasium environment
│   │   └── source_database.py   # Information source simulation
│   │
│   ├── rl/                       # RL algorithms
│   │   ├── dqn_trainer.py       # DQN implementation
│   │   ├── ppo_trainer.py       # PPO implementation
│   │   └── reward_functions.py  # Reward engineering
│   │
│   ├── tools/                    # Agent tools
│   │   ├── search_tool.py       # Search functionality
│   │   ├── evaluation_tool.py   # Source evaluation
│   │   └── synthesis_tool.py    # Information synthesis
│   │
│   ├── orchestration/            # Multi-agent coordination
│   │   └── controller.py        # Agent orchestration
│   │
│   └── utils/                    # Utilities
│       ├── config.py            # Configuration management
│       ├── logger.py            # Logging utilities
│       └── metrics.py           # Performance metrics
│
├── tests/                        # Test suite
├── experiments/                  # Training & evaluation scripts
├── configs/                      # Configuration files
├── notebooks/                    # Jupyter notebooks for analysis
├── docs/                         # Documentation
├── checkpoints/                  # Model checkpoints (created during training)
├── logs/                         # Training logs (created during training)
└── results/                      # Results and visualizations (created)
```

---

## 🧠 System Architecture

### Environment Design

The `ResearchEnvironment` simulates a realistic research scenario where an agent must:

1. **Search** for relevant information sources
2. **Read** and process source content
3. **Evaluate** source quality and relevance
4. **Synthesize** information into coherent insights

**State Space**: 
- Query embedding vector (64-dim)
- Visited sources binary vector (100-dim)
- Current synthesis quality
- Step count and other metadata

**Action Space**:
- Action type: `[search, read, evaluate, synthesize]`
- Source ID: `[0-99]`

**Reward Structure**:
- Positive reward for reading relevant, high-quality sources
- Bonus for effective synthesis
- Small penalty for inefficiency
- Large bonus for high final synthesis quality

### RL Algorithms

#### 1. DQN (Deep Q-Network)
- **Type**: Value-based learning
- **Network**: 3-layer MLP with 256 hidden units
- **Experience Replay**: Buffer size 100k
- **Target Network**: Updated every 1000 steps
- **Exploration**: ε-greedy with decay

#### 2. PPO (Proximal Policy Optimization)  
- **Type**: Policy gradient
- **Network**: Shared actor-critic with 256 hidden units
- **Optimization**: Clipped surrogate objective
- **Advantage Estimation**: GAE with λ=0.95
- **Training**: Mini-batch updates with 10 epochs

---

## 🔧 Configuration

### DQN Configuration (`configs/dqn_config.yaml`)

```yaml
environment:
  num_sources: 100
  num_topics: 10
  max_steps: 50
  embedding_dim: 64

dqn:
  learning_rate: 0.0001
  buffer_size: 100000
  batch_size: 64
  gamma: 0.99
  exploration_initial_eps: 1.0
  exploration_final_eps: 0.05
  exploration_fraction: 0.3

training:
  total_timesteps: 500000
  eval_freq: 10000
  n_eval_episodes: 20
  seed: 42
```

### PPO Configuration (`configs/ppo_config.yaml`)

```yaml
environment:
  num_sources: 100
  num_topics: 10
  max_steps: 50
  embedding_dim: 64

ppo:
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  clip_range: 0.2
  ent_coef: 0.01

training:
  total_timesteps: 500000
  eval_freq: 10000
  n_eval_episodes: 20
  seed: 42
```

---

## 📊 Training & Evaluation

### Training Scripts

**DQN Training** (`experiments/train_dqn.py`):
```python
from src.environment.research_env import ResearchEnvironment
from src.rl.dqn_trainer import DQNTrainer
from src.utils.config import ProjectConfig

# Load configuration
config = ProjectConfig.from_yaml('configs/dqn_config.yaml')

# Create environment
env = ResearchEnvironment(
    num_sources=config.environment.num_sources,
    num_topics=config.environment.num_topics,
    max_steps=config.environment.max_steps,
    seed=config.training.seed
)

# Train DQN agent
trainer = DQNTrainer(env, config)
trainer.train(total_timesteps=config.training.total_timesteps)
trainer.save('checkpoints/dqn_final.zip')
```

**PPO Training** (`experiments/train_ppo.py`):
```python
from src.environment.research_env import ResearchEnvironment
from src.rl.ppo_trainer import PPOTrainer
from src.utils.config import ProjectConfig

# Load configuration
config = ProjectConfig.from_yaml('configs/ppo_config.yaml')

# Create environment
env = ResearchEnvironment(
    num_sources=config.environment.num_sources,
    num_topics=config.environment.num_topics,
    max_steps=config.environment.max_steps,
    seed=config.training.seed
)

# Train PPO agent
trainer = PPOTrainer(env, config)
trainer.train(total_timesteps=config.training.total_timesteps)
trainer.save('checkpoints/ppo_final.zip')
```

### Evaluation

```bash
# Evaluate DQN
python experiments/evaluate.py \
  --model-path checkpoints/dqn_final.zip \
  --algorithm dqn \
  --n-episodes 100 \
  --render

# Evaluate PPO
python experiments/evaluate.py \
  --model-path checkpoints/ppo_final.zip \
  --algorithm ppo \
  --n-episodes 100 \
  --render
```

### Visualization

```bash
# Generate all plots
python experiments/visualize.py --logdir logs/

# This creates:
# - Learning curves (reward over time)
# - Moving averages
# - DQN vs PPO comparison
# - Episode length analysis
# - Synthesis quality progression
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_environment.py -v

# Run with debugging
pytest tests/ -v -s
```

### Test Coverage

- `test_environment.py`: Environment mechanics, rewards, termination
- `test_agents.py`: Agent behavior, action selection, memory
- `test_rl.py`: RL algorithm updates, convergence
- `test_tools.py`: Tool functionality and integration

---

## 📈 Key Metrics

The system tracks comprehensive metrics:

### Training Metrics
- **Episode Reward**: Total reward per episode
- **Episode Length**: Steps taken per episode
- **Synthesis Quality**: Quality of final synthesis
- **Sources Visited**: Number of unique sources accessed
- **Loss Values**: Q-loss (DQN), actor loss, critic loss (PPO)

### Evaluation Metrics
- **Mean Reward**: Average reward over evaluation episodes
- **Success Rate**: Percentage achieving high synthesis quality
- **Efficiency**: Ratio of synthesis quality to steps taken
- **Learning Curve**: Improvement trajectory
- **Convergence Rate**: Speed of reaching stable performance

### Analysis Metrics
- **Learning Efficiency**: Improvement from early to late training
- **Stability Score**: Consistency of performance
- **Convergence Analysis**: Detection of convergence point

---

## 🎓 Usage Examples

### Example 1: Custom Environment

```python
from src.environment.research_env import ResearchEnvironment

# Create custom environment
env = ResearchEnvironment(
    num_sources=200,  # More sources
    num_topics=15,    # More topics
    max_steps=100,    # Longer episodes
    seed=123
)

obs, info = env.reset()
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

### Example 2: Loading Pre-trained Agent

```python
from stable_baselines3 import DQN
from src.environment.research_env import ResearchEnvironment

# Load environment and model
env = ResearchEnvironment()
model = DQN.load("checkpoints/dqn_final.zip")

# Run inference
obs, info = env.reset()
for _ in range(50):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Reward: {reward:.3f}, Synthesis Quality: {info['synthesis_quality']:.3f}")
    if terminated or truncated:
        break
```

### Example 3: Custom Reward Function

```python
from src.rl.reward_functions import RewardFunction

class CustomReward(RewardFunction):
    def compute_reward(self, state, action, next_state, info):
        # Custom logic
        base_reward = super().compute_reward(state, action, next_state, info)
        
        # Add bonus for diverse sources
        diversity_bonus = len(info['visited_sources']) * 0.1
        
        return base_reward + diversity_bonus
```

---

## 🔬 Experimental Results (Expected)

### DQN Performance
- **Convergence**: ~200k steps
- **Final Mean Reward**: 8.5 ± 1.2
- **Synthesis Quality**: 0.78 ± 0.08
- **Training Time**: ~2-3 hours (CPU)

### PPO Performance
- **Convergence**: ~150k steps
- **Final Mean Reward**: 9.2 ± 0.9
- **Synthesis Quality**: 0.82 ± 0.06
- **Training Time**: ~3-4 hours (CPU)

### Comparison
PPO generally shows:
- Faster convergence
- More stable learning
- Better final performance
- Higher sample efficiency

---

## 🚨 Troubleshooting

### Common Issues

**1. Import Errors**
```bash
# Make sure you've installed the package
pip install -e .

# Or add src to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

**2. CUDA/GPU Issues**
```python
# Force CPU usage in config
training:
  device: "cpu"
```

**3. Memory Issues**
```python
# Reduce buffer size in config
dqn:
  buffer_size: 50000  # Instead of 100000
```

**4. Slow Training**
```python
# Reduce environment complexity
environment:
  num_sources: 50      # Instead of 100
  max_steps: 30        # Instead of 50
```

---

## 📚 Documentation

### Mathematical Formulations

**DQN Update**:
$$L(\\theta) = \\mathbb{E}_{(s,a,r,s') \\sim \\mathcal{D}} \\left[ \\left( r + \\gamma \\max_{a'} Q_{\\theta^-}(s', a') - Q_\\theta(s, a) \\right)^2 \\right]$$

**PPO Objective**:
$$L^{CLIP}(\\theta) = \\mathbb{E}_t \\left[ \\min\\left( r_t(\\theta) \\hat{A}_t, \\text{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon) \\hat{A}_t \\right) \\right]$$

where $r_t(\\theta) = \\frac{\\pi_\\theta(a_t|s_t)}{\\pi_{\\theta_{old}}(a_t|s_t)}$

### API Documentation

Full API documentation can be generated with Sphinx:

```bash
cd docs/
make html
open _build/html/index.html
```

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8
- Use type hints
- Write docstrings for all functions/classes
- Add unit tests for new features
- Run `black` and `flake8` before committing

```bash
# Format code
black src/ tests/

# Check style
flake8 src/ tests/

# Type checking
mypy src/
```

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **Stable-Baselines3**: For excellent RL implementations
- **Gymnasium**: For the environment interface
- **PyTorch**: For deep learning capabilities
- **Anthropic**: For providing context and guidance

---

## 📧 Contact

- **Author**: Your Name
- **Email**: your.email@example.com
- **GitHub**: [@yourusername](https://github.com/yourusername)

---

## 🗺️ Roadmap

### Completed ✅
- [x] DQN implementation
- [x] PPO implementation
- [x] Environment design
- [x] Memory systems
- [x] Metrics tracking
- [x] Visualization tools

### In Progress 🚧
- [ ] Multi-agent coordination
- [ ] Transfer learning
- [ ] Real API integration

### Planned 📋
- [ ] Curriculum learning
- [ ] Meta-learning capabilities
- [ ] Web interface
- [ ] Cloud deployment

---

**Last Updated**: December 2024
**Version**: 1.0.0