# Create diagnose_dqn.py
from stable_baselines3 import DQN
from src.environment.research_env import ResearchEnvironment
import numpy as np
from collections import Counter

env = ResearchEnvironment(seed=42)
model = DQN.load("checkpoints/dqn_final.zip")

# Track what actions it takes
actions_taken = []
action_types = []

for episode in range(10):
    obs, info = env.reset()
    episode_actions = []
    
    for step in range(50):
        action, _ = model.predict(obs, deterministic=True)
        
        # Decode action
        action_type = action // 100
        source_id = action % 100
        
        actions_taken.append(action)
        action_types.append(action_type)
        episode_actions.append((action_type, source_id))
        
        obs, reward, done, trunc, info = env.step(action)
        
        if done or trunc:
            break
    
    print(f"\nEpisode {episode+1}:")
    print(f"  Actions: {Counter([a[0] for a in episode_actions])}")
    print(f"  Sources: {info['visited_sources']}")
    print(f"  Quality: {info['synthesis_quality']:.3f}")

print("\n" + "="*60)
print("Overall Action Distribution:")
action_names = {0: "Search", 1: "Read", 2: "Evaluate", 3: "Synthesize"}
type_counts = Counter(action_types)
for action_type, count in sorted(type_counts.items()):
    print(f"  {action_names[action_type]}: {count} times")