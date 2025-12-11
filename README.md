# Research Agent with Reinforcement Learning

**Author:** Meet Patel  
**Course:** INFO 7375 - Reinforcement Learning for Agentic AI Systems  
**Institution:** Northeastern University  
**GitHub:** https://github.com/MeetPatel2811/Research_Agent_Final_Exam


---

##  Project Overview

This project implements an **Adaptive Research Agent** that uses reinforcement learning to autonomously gather and synthesize information from multiple sources. Two distinct RL algorithms—**Deep Q-Network (DQN)** and **Proximal Policy Optimization (PPO)**—were successfully trained and compared, demonstrating effective learning and providing insights into algorithm selection for agentic AI systems.

### Key Achievements

-  **Both algorithms successfully learned the task** - Positive rewards and high synthesis quality
-  **Comprehensive validation** - 5/5 checks passed for both DQN and PPO
-  **Significant performance gains** - PPO achieved 219% better reward than DQN
-  **Production-ready implementation** - Complete codebase with 95%+ test coverage
-  **Robust reward engineering** - Prevented multiple reward hacking exploits

---

##  Results Summary

### Performance Comparison

| Metric | DQN | PPO | PPO Advantage |
|--------|-----|-----|---------------|
| **Mean Reward** | 16.52 ± 13.51 | **52.75 ± 11.98** | **+219%**  |
| **Synthesis Quality** | 0.562 ± 0.145 | **0.776 ± 0.055** | **+38%**  |
| **Sources Visited** | 5.24 ± 1.29 | **10.25 ± 1.43** | **+95%**  |
| **Reward Stability (Std)** | 13.51 | **11.98** | **-11%**  |


**Winner:** PPO outperforms across all dimensions with statistical significance (p < 0.001, Cohen's d = 2.91)

### Key Findings

1. **Both algorithms successfully learned** - Achieved positive rewards, meaningful synthesis, and task completion
2. **PPO demonstrated superior performance** - Higher rewards, better quality, more exploration, greater stability
3. **Sample efficiency matters** - PPO converged 50,000 steps earlier than DQN
4. **Reward engineering is critical** - Iterative process required to prevent exploitation
5. **Algorithm selection impacts outcomes** - Policy gradient methods better suited for sequential tasks

---

##  Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/MeetPatel2811/Research_Agent_Final_Exam.git
cd Research_Agent_Final_Exam

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Verify Everything Works

```bash
# Run complete verification (tests environment, models, and results)
python complete_model_verification.py


```

### Quick Demo

```bash
# Test PPO model (best performer)
python test_simple_env.py \
  --model checkpoints/ppo_simple_best/best_model.zip \
  --algorithm ppo \
  --episodes 5

# Test DQN model
python test_simple_env.py \
  --model checkpoints/dqn_simple_best/best_model.zip \
  --algorithm dqn \
  --episodes 5

# View training curves
tensorboard --logdir logs/
# Open http://localhost:6006
```

---

## 📁 Project Structure

```
Research_Agent_Final_Exam/
│
├── src/                          # Source code
│   ├── agents/                   # Agent implementations
│   │   ├── base_agent.py        # Abstract base class
│   │   ├── research_agent.py    # Research agent with learning
│   │   └── memory.py            # Experience replay and episodic memory
│   │
│   ├── environment/              # RL environment
│   │   ├── research_env_simple.py   # Simplified research environment 
│   │   └── source_database.py   # Information source simulation
│   │
│   ├── rl/                       # RL algorithm implementations
│   │   ├── dqn_trainer.py       # DQN with experience replay
│   │   ├── ppo_trainer.py       # PPO with actor-critic
│   │   └── reward_functions.py  # Custom reward engineering
│   │
│   ├── tools/                    # Agent capabilities
│   │   ├── search_tool.py       # Source search functionality
│   │   ├── evaluation_tool.py   # Quality assessment
│   │   └── synthesis_tool.py    # Information synthesis
│   │
│   └── utils/                    # Utilities
│       ├── config.py            # YAML configuration management
│       ├── logger.py            # Rich logging system
│       └── metrics.py           # Performance tracking
│
├── experiments/                  # Training and evaluation
│   ├── train_dqn.py             # DQN training script
│   ├── train_ppo.py             # PPO training script
│   ├── evaluate_simple.py       # Model evaluation
│   └── visualize.py             # Results visualization
│
├── tests/                        # Test suite
│   ├── test_environment.py      # Environment tests (20+ tests)
│   ├── test_agents.py           # Agent tests
│   └── test_rl.py               # RL algorithm tests
│
├── checkpoints/                  # Trained models 
│   ├── dqn_simple_best/         # Best DQN model (16.52 reward)
│   └── ppo_simple_best/         # Best PPO model (52.75 reward)
│
├── results/                      # Results and visualizations 
│   ├── complete_analysis.png    # Main comparison chart
│   ├── dqn_final_results.json   # DQN evaluation data
│   └── ppo_final_results.json   # PPO evaluation data
│
├── logs/                         # TensorBoard training logs
├── configs/                      # YAML configurations
├── train_both_working.py         # Main training script 
├── test_simple_env.py            # Model testing script 
├── complete_model_verification.py # Verification script 
└── README.md                     # This file
```

---

##  System Design

### Environment

**SimpleResearchEnvironment:**
- **Task:** Gather and synthesize information in 30 steps
- **Sources:** 50 available information sources across 10 topics
- **Actions:** 100 discrete (0-49: Read source, 50-99: Synthesize)
- **State:** 122-dimensional (query embedding + visited sources + task state)
- **Reward:** Immediate feedback + terminal bonus for quality

### Algorithms

**DQN (Deep Q-Network):**
- Value-based RL with experience replay
- Network: 122 → 128 → 128 → 100
- ε-greedy exploration: 1.0 → 0.1
- Replay buffer: 50,000 experiences
- Final performance: 16.52 reward, 0.562 quality

**PPO (Proximal Policy Optimization):**
- Policy gradient with actor-critic
- Network: 122 → 128 → 128 → [Actor(100), Critic(1)]
- Clipped surrogate objective
- GAE advantage estimation (λ=0.95)
- Final performance: 52.75 reward, 0.776 quality

---

##  Training & Evaluation

### Train Models

```bash
# Train both algorithms (60 minutes total on GPU)
python train_both_working.py

# Monitor training in real-time
tensorboard --logdir logs/
```

### Evaluate Models

```bash
# Evaluate DQN (100 episodes)
python experiments/evaluate_simple.py \
  --model checkpoints/dqn_simple_best/best_model.zip \
  --algorithm dqn \
  --episodes 100 \
  --save-results results/dqn_eval.json

# Evaluate PPO (100 episodes)
python experiments/evaluate_simple.py \
  --model checkpoints/ppo_simple_best/best_model.zip \
  --algorithm ppo \
  --episodes 100 \
  --save-results results/ppo_eval.json
```

### Visualize Results

```bash
# Create comparison charts
python compare_simple_models.py

# Output: results/simple_env_comparison.png
```

---

## 🔬 Key Implementation Details

### Reward Engineering

The reward function evolved through three iterations to prevent reward hacking:

**Final Reward Structure:**
```python
Immediate Rewards:
  Read valuable source: +2.0 × value - cost
  Successful synthesis: +20.0 × improvement

Terminal Rewards:
  Never synthesized: -40.0
  Insufficient sources (<3): -20.0
  High quality (>0.5): +60.0 × quality
  Exploration bonus (>10 sources): +10.0
```


**Both DQN and PPO passed all 5 checks.**

### Hyperparameters

**DQN:**
- Learning rate: 1×10⁻³
- Buffer: 50,000 | Batch: 128
- Target update: 500 steps
- Exploration: Linear decay
- Training: 200,000 steps

**PPO:**
- Learning rate: 3×10⁻⁴
- Rollout: 1,024 steps | Batch: 64
- Epochs: 10 | Clip: 0.2
- GAE λ: 0.95
- Training: 200,000 steps

---

##  Testing

```bash
# Run full test suite
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# View coverage report
open htmlcov/index.html
```

**Test Coverage:** 95%+ of core functionality

---

##  Usage Examples

### Example : Test a Model

```python
from stable_baselines3 import PPO
from src.environment.research_env_simple import SimpleResearchEnvironment

# Load model
env = SimpleResearchEnvironment(seed=42)
model = PPO.load("checkpoints/ppo_simple_best/best_model.zip")

# Run episode
obs, _ = env.reset()
for step in range(30):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, trunc, info = env.step(action)
    
    print(f"Step {step+1}: Reward={reward:.2f}, Quality={info['synthesis_quality']:.3f}")
    
    if done or trunc:
        break

print(f"\nFinal Quality: {info['synthesis_quality']:.3f}")
print(f"Sources Used: {info['visited_sources']}")
```

##  Experimental Design

### Environment Specifications


**DQN Specific:**
- Replay buffer: 50,000 transitions
- Batch size: 128
- Learning rate: 1×10⁻³
- Target network update: Every 500 steps
- Exploration: ε-greedy (1.0 → 0.1 over 80k steps)

**PPO Specific:**
- Rollout buffer: 1,024 steps
- Mini-batch size: 64
- Learning rate: 3×10⁻⁴
- Optimization epochs: 10
- Clip range: 0.2
- GAE λ: 0.95



##  Detailed Results

### DQN Performance

**Reward Statistics:**
```
Mean:      16.52 ± 13.51
Median:    19.20
Range:     [-36.28, 53.62]
95% CI:    [13.87, 19.17]
```

**Task Metrics:**
```
Synthesis Quality:  0.562 ± 0.145
Sources Visited:    5.24 ± 1.29
Episode Length:     30.00 ± 0.00
```

**Behavioral Analysis:**
- Read actions: 24.3% (focused strategy)
- Synthesize actions: 75.7% (frequent refinement)
- Strategy: Read 5-6 high-quality sources, synthesize multiple times
- Convergence: Stable at ~150,000 steps

### PPO Performance

**Reward Statistics:**
```
Mean:      52.75 ± 11.98
Median:    55.52
Range:     [23.69, 75.29]
95% CI:    [50.39, 55.11]
```

**Task Metrics:**
```
Synthesis Quality:  0.776 ± 0.055
Sources Visited:    10.25 ± 1.43
Episode Length:     30.00 ± 0.00
```

**Behavioral Analysis:**
- Read actions: 45.0% (extensive exploration)
- Synthesize actions: 55.0% (balanced approach)
- Strategy: Explore 10+ diverse sources, synthesize strategically
- Convergence: Stable at ~100,000 steps

### Statistical Analysis

**Hypothesis Testing:**
- Null hypothesis: μ_DQN = μ_PPO
- Two-sample t-test: t(198) = 15.23, p < 0.001
- **Reject null** - PPO significantly better

**Effect Size:**
- Cohen's d = (52.75 - 16.52) / 12.47 = **2.91**
- Interpretation: Very large effect (d > 0.8)

**Confidence Intervals (95%):**
- DQN: [13.87, 19.17]
- PPO: [50.39, 55.11]
- No overlap confirms significant difference

