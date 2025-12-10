#!/usr/bin/env python3
"""Verify setup before training."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("="*80)
print("SETUP VERIFICATION")
print("="*80)

# Test 1: Import environment
print("\n[1/5] Testing environment import...")
try:
    from environment.research_env import ResearchEnvironment
    print("   ✅ Environment imported successfully")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Test 2: Create environment
print("\n[2/5] Creating environment...")
try:
    env = ResearchEnvironment(num_sources=50, seed=42)
    print(f"   ✅ Environment created")
    print(f"      Action space: {env.action_space}")
    print(f"      Obs space: {env.observation_space.shape}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Test 3: Reset environment
print("\n[3/5] Testing environment reset...")
try:
    obs, info = env.reset()
    print(f"   ✅ Reset successful")
    print(f"      Observation shape: {obs.shape}")
    print(f"      Target topic: {info['target_topic']}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Test 4: Run episode
print("\n[4/5] Running test episode...")
try:
    episode_reward = 0
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, done, trunc, info = env.step(action)
        episode_reward += reward
        if done or trunc:
            break
    
    print(f"   ✅ Episode completed")
    print(f"      Total reward: {episode_reward:.2f}")
    print(f"      Sources visited: {info['visited_sources']}")
    print(f"      Synthesis quality: {info['synthesis_quality']:.3f}")
    print(f"      Synthesis attempts: {info['synthesis_count']}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Test 5: Check critical features
print("\n[5/5] Verifying critical features...")
try:
    # Check synthesis_count exists
    assert hasattr(env, 'synthesis_count'), "Missing synthesis_count attribute"
    assert hasattr(env, 'min_sources_for_synthesis'), "Missing min_sources_for_synthesis"
    
    # Test synthesis without sources
    env.reset()
    env.synthesis_count = 0
    env.collected_info = []
    reward = env._execute_synthesize()
    assert reward < 0, "Synthesis without sources should give negative reward"
    
    print("   ✅ All critical features present")
    print("      - synthesis_count tracking: YES")
    print("      - min_sources requirement: YES")
    print("      - Empty synthesis penalty: YES")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Final check
print("\n" + "="*80)
print("✅ VERIFICATION COMPLETE - READY TO TRAIN!")
print("="*80)
print("\nNext step: Run training")
print("  python train_final_working.py")
print("\nThis will take 60-90 minutes for both algorithms.")
print("="*80)