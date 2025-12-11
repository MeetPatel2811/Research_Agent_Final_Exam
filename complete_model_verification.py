#!/usr/bin/env python3
"""
Complete Model Verification Script
Tests EVERYTHING to ensure both DQN and PPO work correctly.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from environment.research_env_simple import SimpleResearchEnvironment
import numpy as np
from collections import Counter
import json


def verify_environment():
    """Verify the environment is configured correctly."""
    print("\n" + "="*70)
    print("TEST 1: ENVIRONMENT VERIFICATION")
    print("="*70)
    
    try:
        env = SimpleResearchEnvironment(seed=42)
        print("✅ Environment created")
        print(f"   Action space: {env.action_space}")
        print(f"   Observation space: {env.observation_space.shape}")
        print(f"   Max steps: {env.max_steps}")
        print(f"   Num sources: {env.num_sources}")
        
        # Check critical attributes
        assert hasattr(env, 'synthesis_count'), "Missing synthesis_count"
        assert hasattr(env, 'min_sources_for_synthesis'), "Missing min_sources"
        assert env.action_space.n == 100, f"Action space should be 100, got {env.action_space.n}"
        assert env.observation_space.shape == (122,), f"Obs space should be (122,), got {env.observation_space.shape}"
        
        print("✅ All environment attributes present")
        return True
        
    except Exception as e:
        print(f"❌ Environment verification failed: {e}")
        return False


def test_environment_rewards():
    """Test that environment gives positive rewards for good behavior."""
    print("\n" + "="*70)
    print("TEST 2: ENVIRONMENT REWARD STRUCTURE")
    print("="*70)
    
    env = SimpleResearchEnvironment(seed=42)
    obs, info = env.reset()
    
    # Strategy: Read 5 sources, then synthesize
    print("\nTesting optimal strategy:")
    print("  Reading 5 sources, then synthesizing...")
    
    total_reward = 0
    
    # Read 5 sources
    for i in range(5):
        obs, reward, done, trunc, info = env.step(i)
        total_reward += reward
        print(f"  Step {i+1}: Read source {i}, reward={reward:.3f}")
    
    print(f"\n  Sources collected: {len(env.collected_info)}")
    print(f"  Can synthesize: {len(env.collected_info) >= env.min_sources_for_synthesis}")
    
    # Synthesize
    obs, reward, done, trunc, info = env.step(50)
    total_reward += reward
    print(f"\n  Synthesis action: reward={reward:.3f}")
    print(f"  Synthesis quality: {info['synthesis_quality']:.3f}")
    
    # Continue to end of episode
    for step in range(30 - 6):
        obs, reward, done, trunc, info = env.step(51)
        total_reward += reward
        if done or trunc:
            print(f"\n  Episode ended at step {step + 7}")
            break
    
    print(f"\n  FINAL RESULTS:")
    print(f"    Total Reward: {total_reward:.2f}")
    print(f"    Synthesis Quality: {info['synthesis_quality']:.3f}")
    print(f"    Sources Visited: {info['visited_sources']}")
    
    if total_reward > 0:
        print("\n  ✅ Environment gives POSITIVE rewards for good behavior")
        return True
    else:
        print("\n  ❌ WARNING: Even good behavior gets negative rewards!")
        print("     Your environment file may still have issues")
        return False


def verify_model_exists(model_path, algorithm_name):
    """Check if model file exists."""
    print(f"\n  Checking {algorithm_name} model...")
    
    if not Path(model_path).exists():
        print(f"  ❌ Model not found: {model_path}")
        return False
    
    print(f"  ✅ Model file exists: {model_path}")
    return True


def verify_model_compatibility(model_path, algorithm):
    """Verify model can be loaded with correct environment."""
    print(f"\n  Testing {algorithm.upper()} compatibility...")
    
    try:
        env = SimpleResearchEnvironment(seed=42)
        
        if algorithm == 'dqn':
            model = DQN.load(model_path, env=env)
        else:
            model = PPO.load(model_path, env=env)
        
        print(f"  ✅ Model loaded successfully")
        print(f"     Model observation space: {model.observation_space.shape}")
        print(f"     Environment obs space: {env.observation_space.shape}")
        
        if model.observation_space.shape == env.observation_space.shape:
            print(f"  ✅ Observation spaces match!")
            return True, model
        else:
            print(f"  ❌ MISMATCH! Model won't work with this environment")
            return False, None
            
    except Exception as e:
        print(f"  ❌ Failed to load: {e}")
        return False, None


def test_model_performance(model, algorithm_name, n_episodes=10):
    """Test model performance comprehensively."""
    print(f"\n" + "="*70)
    print(f"TEST 3: {algorithm_name.upper()} MODEL PERFORMANCE")
    print("="*70)
    
    env = SimpleResearchEnvironment(seed=999)
    
    episode_rewards = []
    episode_qualities = []
    episode_sources = []
    all_actions = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_actions = []
        
        for step in range(30):
            action, _ = model.predict(obs, deterministic=True)
            action_int = int(action)
            
            # Track action type
            action_type = 'read' if action_int < 50 else 'synthesize'
            episode_actions.append(action_type)
            all_actions.append(action_type)
            
            obs, reward, done, trunc, info = env.step(action)
            episode_reward += reward
            
            if done or trunc:
                break
        
        episode_rewards.append(episode_reward)
        episode_qualities.append(info['synthesis_quality'])
        episode_sources.append(info['visited_sources'])
        
        if ep < 3:  # Show first 3 episodes in detail
            action_dist = Counter(episode_actions)
            print(f"\nEpisode {ep+1}:")
            print(f"  Reward: {episode_reward:.2f}")
            print(f"  Quality: {info['synthesis_quality']:.3f}")
            print(f"  Sources: {info['visited_sources']}")
            print(f"  Actions: {dict(action_dist)}")
    
    # Calculate statistics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_quality = np.mean(episode_qualities)
    mean_sources = np.mean(episode_sources)
    
    action_dist = Counter(all_actions)
    total_actions = len(all_actions)
    
    print(f"\n" + "-"*70)
    print("SUMMARY STATISTICS:")
    print("-"*70)
    print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Mean Quality: {mean_quality:.3f}")
    print(f"Mean Sources: {mean_sources:.1f}")
    
    print(f"\nAction Distribution:")
    for action_type in ['read', 'synthesize']:
        count = action_dist.get(action_type, 0)
        pct = (count / total_actions * 100) if total_actions > 0 else 0
        print(f"  {action_type.capitalize()}: {count} ({pct:.1f}%)")
    
    # Validation checks
    print(f"\n" + "-"*70)
    print("VALIDATION CHECKS:")
    print("-"*70)
    
    checks_passed = 0
    checks_total = 5
    
    # Check 1: Positive reward
    if mean_reward > 0:
        print("✅ PASS: Positive mean reward")
        checks_passed += 1
    else:
        print(f"❌ FAIL: Negative mean reward ({mean_reward:.2f})")
    
    # Check 2: Synthesis quality
    if mean_quality > 0.3:
        print(f"✅ PASS: Good synthesis quality ({mean_quality:.3f})")
        checks_passed += 1
    else:
        print(f"❌ FAIL: Low synthesis quality ({mean_quality:.3f})")
    
    # Check 3: Sources visited
    if mean_sources >= 3:
        print(f"✅ PASS: Visiting multiple sources ({mean_sources:.1f})")
        checks_passed += 1
    else:
        print(f"❌ FAIL: Not enough sources ({mean_sources:.1f})")
    
    # Check 4: Action diversity
    unique_actions = len(set(all_actions))
    if unique_actions >= 2:  # At least both action types
        print(f"✅ PASS: Using both action types")
        checks_passed += 1
    else:
        print(f"❌ FAIL: Only using one action type")
    
    # Check 5: Actually synthesizing
    synth_count = action_dist.get('synthesize', 0)
    if synth_count > 0:
        print(f"✅ PASS: Performing synthesis ({synth_count} times)")
        checks_passed += 1
    else:
        print(f"❌ FAIL: Never synthesizing")
    
    print(f"\n" + "="*70)
    print(f"VERDICT: {checks_passed}/{checks_total} checks passed")
    print("="*70)
    
    if checks_passed >= 4:
        print("🎉 EXCELLENT: Model working correctly!")
        status = "PASS"
    elif checks_passed >= 3:
        print("⚠️  PARTIAL: Model partially working, some issues")
        status = "PARTIAL"
    else:
        print("❌ FAILED: Model not learning correctly")
        status = "FAIL"
    
    return {
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_quality': mean_quality,
        'mean_sources': mean_sources,
        'checks_passed': checks_passed,
        'checks_total': checks_total,
        'status': status
    }


def main():
    """Run complete verification."""
    print("="*70)
    print("COMPLETE MODEL VERIFICATION")
    print("="*70)
    print("This will test both DQN and PPO models thoroughly")
    print("="*70)
    
    # Test environment first
    if not verify_environment():
        print("\n❌ Environment verification failed!")
        print("Fix the environment before testing models")
        return
    
    # Test environment rewards
    if not test_environment_rewards():
        print("\n❌ Environment reward structure has issues!")
        print("Even optimal behavior gets negative rewards")
        return
    
    # Test DQN
    print("\n" + "="*70)
    print("TESTING DQN MODEL")
    print("="*70)
    
    dqn_path = "checkpoints/dqn_simple_best/best_model.zip"
    
    if not verify_model_exists(dqn_path, "DQN"):
        print("❌ DQN model not found - need to train first")
        dqn_results = None
    else:
        compatible, dqn_model = verify_model_compatibility(dqn_path, 'dqn')
        
        if not compatible:
            print("❌ DQN model incompatible - need to retrain with simple environment")
            dqn_results = None
        else:
            dqn_results = test_model_performance(dqn_model, "DQN", n_episodes=10)
    
    # Test PPO
    print("\n" + "="*70)
    print("TESTING PPO MODEL")
    print("="*70)
    
    ppo_path = "checkpoints/ppo_simple_best/best_model.zip"
    
    if not verify_model_exists(ppo_path, "PPO"):
        print("❌ PPO model not found - need to train first")
        ppo_results = None
    else:
        compatible, ppo_model = verify_model_compatibility(ppo_path, 'ppo')
        
        if not compatible:
            print("❌ PPO model incompatible - need to retrain with simple environment")
            ppo_results = None
        else:
            ppo_results = test_model_performance(ppo_model, "PPO", n_episodes=10)
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL VERIFICATION SUMMARY")
    print("="*70)
    
    summary = {
        'dqn': dqn_results,
        'ppo': ppo_results,
        'timestamp': str(Path.ctime(Path(__file__)))
    }
    
    if dqn_results:
        print(f"\nDQN Status: {dqn_results['status']}")
        print(f"  Mean Reward: {dqn_results['mean_reward']:.2f}")
        print(f"  Synthesis Quality: {dqn_results['mean_quality']:.3f}")
        print(f"  Validation: {dqn_results['checks_passed']}/{dqn_results['checks_total']}")
    else:
        print(f"\nDQN Status: NOT AVAILABLE")
    
    if ppo_results:
        print(f"\nPPO Status: {ppo_results['status']}")
        print(f"  Mean Reward: {ppo_results['mean_reward']:.2f}")
        print(f"  Synthesis Quality: {ppo_results['mean_quality']:.3f}")
        print(f"  Validation: {ppo_results['checks_passed']}/{ppo_results['checks_total']}")
    else:
        print(f"\nPPO Status: NOT AVAILABLE")
    
    # Overall verdict
    print("\n" + "="*70)
    
    if dqn_results and ppo_results:
        if dqn_results['status'] in ['PASS', 'PARTIAL'] and ppo_results['status'] in ['PASS', 'PARTIAL']:
            print("🎉 BOTH MODELS WORKING!")
            print("="*70)
            print("\n✅ Ready for:")
            print("   - Technical report")
            print("   - Demonstration video")
            print("   - Final submission")
            
            # Save results
            with open('results/verification_results.json', 'w') as f:
                json.dump(summary, f, indent=2)
            print("\n✅ Results saved to results/verification_results.json")
            
        else:
            print("⚠️  SOME ISSUES FOUND")
            print("="*70)
            
            if dqn_results['status'] == 'FAIL':
                print("\n❌ DQN needs retraining:")
                print("   python train_both_working.py")
            
            if ppo_results['status'] == 'FAIL':
                print("\n❌ PPO needs retraining:")
                print("   python train_both_working.py")
    else:
        print("❌ MODELS NOT AVAILABLE")
        print("="*70)
        print("\nYou need to train models first:")
        print("   python train_both_working.py")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()