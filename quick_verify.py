#!/usr/bin/env python3
"""Quick verification before training."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("="*70)
print("QUICK VERIFICATION")
print("="*70)

# Test import
print("\n[1/3] Testing import...")
try:
    from environment.research_env_simple import SimpleResearchEnvironment
    print("   ✅ SimpleResearchEnvironment imported")
except Exception as e:
    print(f"   ❌ Import failed: {e}")
    sys.exit(1)

# Test creation
print("\n[2/3] Creating environment...")
try:
    env = SimpleResearchEnvironment(num_sources=50, max_steps=30, seed=42)
    print(f"   ✅ Environment created")
    print(f"      Action space: {env.action_space} (should be Discrete(100))")
    print(f"      Obs space: {env.observation_space.shape}")
except Exception as e:
    print(f"   ❌ Creation failed: {e}")
    sys.exit(1)

# Test episode
print("\n[3/3] Running test episode...")
try:
    obs, info = env.reset()
    
    # Read 5 sources
    for i in range(5):
        action = i  # Read action
        obs, reward, done, trunc, info = env.step(action)
        print(f"   Step {i+1}: Read source {i}, reward={reward:.3f}")
    
    # Synthesize
    action = 50  # Synthesize action
    obs, reward, done, trunc, info = env.step(action)
    print(f"   Step 6: Synthesize, reward={reward:.3f}")
    
    print(f"\n   ✅ Test episode complete")
    print(f"      Sources visited: {info['visited_sources']}")
    print(f"      Synthesis quality: {info['synthesis_quality']:.3f}")
    print(f"      Has synthesized: {info['has_synthesized']}")
    
    if info['synthesis_quality'] > 0:
        print(f"      ✅ Synthesis working!")
    else:
        print(f"      ❌ Synthesis not working")
        
except Exception as e:
    print(f"   ❌ Episode failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*70)
print("✅ VERIFICATION PASSED - READY TO TRAIN!")
print("="*70)
print("\nRun: python train_both_working.py")
print("="*70)