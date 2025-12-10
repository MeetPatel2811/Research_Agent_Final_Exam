"""Enhanced diagnostic tool to check if model learned correctly."""

from stable_baselines3 import DQN, PPO
from src.environment.research_env import ResearchEnvironment
import numpy as np
from collections import Counter
import argparse


def diagnose_model(model_path, algorithm, n_episodes=10):
    """
    Diagnose model behavior to detect reward hacking.
    
    Args:
        model_path: Path to trained model
        algorithm: 'dqn' or 'ppo'
        n_episodes: Number of episodes to test
    """
    print("="*70)
    print(f"DIAGNOSING {algorithm.upper()} MODEL")
    print("="*70)
    print(f"Model: {model_path}")
    print(f"Episodes: {n_episodes}")
    print("="*70)
    
    # Load model
    env = ResearchEnvironment(seed=42)
    if algorithm.lower() == 'dqn':
        model = DQN.load(model_path)
    elif algorithm.lower() == 'ppo':
        model = PPO.load(model_path)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    # Track metrics
    all_actions = []
    all_action_types = []
    episode_metrics = []
    
    action_names = {0: "Search", 1: "Read", 2: "Evaluate", 3: "Synthesize"}
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_actions = []
        episode_rewards = []
        
        for step in range(50):
            action, _ = model.predict(obs, deterministic=True)
            
            # Decode action
            action_type = int(action) // 100
            source_id = int(action) % 100
            
            all_actions.append(int(action))
            all_action_types.append(action_type)
            episode_actions.append((action_type, source_id))
            
            obs, reward, done, trunc, info = env.step(action)
            episode_rewards.append(reward)
            
            if done or trunc:
                break
        
        # Episode summary
        action_dist = Counter([a[0] for a in episode_actions])
        total_reward = sum(episode_rewards)
        
        episode_metrics.append({
            'actions': action_dist,
            'sources': info['visited_sources'],
            'quality': info['synthesis_quality'],
            'reward': total_reward,
            'evaluations': info.get('evaluation_count', 0)
        })
        
        print(f"\nEpisode {episode+1}:")
        print(f"  Actions: {dict([(action_names[k], v) for k, v in action_dist.items()])}")
        print(f"  Sources Visited: {info['visited_sources']}")
        print(f"  Synthesis Quality: {info['synthesis_quality']:.3f}")
        print(f"  Total Reward: {total_reward:.2f}")
        print(f"  Evaluations: {info.get('evaluation_count', 0)}")
    
    # Overall statistics
    print("\n" + "="*70)
    print("OVERALL STATISTICS")
    print("="*70)
    
    type_counts = Counter(all_action_types)
    total_actions = len(all_action_types)
    
    print("\nAction Distribution:")
    for action_type in sorted(type_counts.keys()):
        count = type_counts[action_type]
        pct = (count / total_actions) * 100
        print(f"  {action_names[action_type]:<12}: {count:4d} ({pct:5.1f}%)")
    
    avg_sources = np.mean([m['sources'] for m in episode_metrics])
    avg_quality = np.mean([m['quality'] for m in episode_metrics])
    avg_reward = np.mean([m['reward'] for m in episode_metrics])
    avg_evals = np.mean([m['evaluations'] for m in episode_metrics])
    
    print(f"\nAverage Metrics:")
    print(f"  Sources Visited: {avg_sources:.1f}")
    print(f"  Synthesis Quality: {avg_quality:.3f}")
    print(f"  Episode Reward: {avg_reward:.2f}")
    print(f"  Evaluations: {avg_evals:.1f}")
    
    # Validation checks
    print("\n" + "="*70)
    print("VALIDATION CHECKS")
    print("="*70)
    
    passed = 0
    total = 0
    
    # Check 1: Synthesis quality
    total += 1
    if avg_quality > 0.3:
        print("✅ PASSED: Synthesis quality > 0.3")
        passed += 1
    else:
        print(f"❌ FAILED: Synthesis quality too low ({avg_quality:.3f})")
    
    # Check 2: Sources visited
    total += 1
    if avg_sources > 3:
        print("✅ PASSED: Visiting multiple sources (> 3)")
        passed += 1
    else:
        print(f"❌ FAILED: Not enough sources visited ({avg_sources:.1f})")
    
    # Check 3: Action diversity
    total += 1
    unique_actions = len(set(all_actions))
    if unique_actions > 20:
        print("✅ PASSED: Good action diversity (> 20 unique)")
        passed += 1
    else:
        print(f"❌ FAILED: Low action diversity ({unique_actions} unique)")
    
    # Check 4: Not spamming evaluate
    total += 1
    eval_pct = (type_counts.get(2, 0) / total_actions) * 100
    if eval_pct < 60:
        print("✅ PASSED: Not spamming evaluate (< 60%)")
        passed += 1
    else:
        print(f"❌ FAILED: Spamming evaluate ({eval_pct:.1f}%)")
    
    # Check 5: Actually synthesizing
    total += 1
    synth_count = type_counts.get(3, 0)
    if synth_count > 0:
        print("✅ PASSED: Performing synthesis")
        passed += 1
    else:
        print("❌ FAILED: Never synthesizing")
    
    # Overall verdict
    print("\n" + "="*70)
    print(f"VERDICT: {passed}/{total} checks passed")
    print("="*70)
    
    if passed == total:
        print("🎉 EXCELLENT: Model learned the task correctly!")
    elif passed >= 3:
        print("⚠️  PARTIAL: Model partially learned, needs improvement")
    else:
        print("❌ FAILED: Model likely using reward hacking")
    
    print("="*70)
    
    return episode_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose RL model behavior")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--algorithm", type=str, required=True, choices=['dqn', 'ppo'])
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    
    args = parser.parse_args()
    
    diagnose_model(args.model, args.algorithm, args.episodes)