#!/usr/bin/env python3
"""
Monitor training progress and automatically run diagnostics when complete.
"""

import sys
from pathlib import Path
import time
import subprocess
import os
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent / "src"))

def check_training_processes():
    """Check if training processes are running."""
    try:
        result = subprocess.run(
            ['ps', 'aux'],
            capture_output=True,
            text=True
        )
        processes = result.stdout
        
        dqn_training = 'retrain_dqn_positive.py' in processes or 'train_both_final.py' in processes
        ppo_training = 'train_both_final.py' in processes
        
        return dqn_training, ppo_training
    except:
        return False, False

def get_model_timestamp(model_path):
    """Get the last modification time of a model file."""
    path = Path(model_path)
    if path.exists():
        return datetime.fromtimestamp(path.stat().st_mtime)
    return None

def run_diagnostics():
    """Run diagnostics for both models."""
    print("\n" + "="*80)
    print("RUNNING DIAGNOSTICS")
    print("="*80)
    
    # DQN Diagnostics
    print("\n" + "-"*80)
    print("DQN DIAGNOSTICS")
    print("-"*80)
    try:
        result = subprocess.run(
            ['python', 'diagnose_model.py', 
             '--model', 'checkpoints/dqn_final_best/best_model.zip',
             '--algorithm', 'dqn',
             '--episodes', '10'],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print(f"Error running DQN diagnostics: {e}")
    
    # PPO Diagnostics
    print("\n" + "-"*80)
    print("PPO DIAGNOSTICS")
    print("-"*80)
    try:
        result = subprocess.run(
            ['python', 'diagnose_model.py',
             '--model', 'checkpoints/ppo_final_best/best_model.zip',
             '--algorithm', 'ppo',
             '--episodes', '10'],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print(f"Error running PPO diagnostics: {e}")

def check_model_stability(model_path, stability_time=60):
    """Check if model file hasn't changed for stability_time seconds."""
    path = Path(model_path)
    if not path.exists():
        return False
    
    mtime = path.stat().st_mtime
    time_since_update = time.time() - mtime
    
    return time_since_update >= stability_time

def main():
    """Main monitoring loop."""
    print("="*80)
    print("TRAINING MONITOR")
    print("="*80)
    print("Monitoring training progress...")
    print("Will automatically run diagnostics when training completes.")
    print("Press Ctrl+C to stop monitoring.")
    print("="*80)
    
    dqn_path = Path("checkpoints/dqn_final_best/best_model.zip")
    ppo_path = Path("checkpoints/ppo_final_best/best_model.zip")
    
    dqn_last_check = None
    ppo_last_check = None
    dqn_stable = False
    ppo_stable = False
    diagnostics_run = False
    
    check_interval = 30  # Check every 30 seconds
    stability_time = 120  # Consider stable if unchanged for 2 minutes
    
    try:
        while True:
            # Check training processes
            dqn_training, ppo_training = check_training_processes()
            
            # Check model timestamps
            dqn_time = get_model_timestamp(dqn_path)
            ppo_time = get_model_timestamp(ppo_path)
            
            # Update status
            status = []
            status.append(f"\n[{datetime.now().strftime('%H:%M:%S')}] Status Update:")
            
            if dqn_training:
                status.append("  DQN:  🔄 Training...")
            elif dqn_time:
                if dqn_time != dqn_last_check:
                    status.append(f"  DQN:  ✅ Updated at {dqn_time.strftime('%H:%M:%S')}")
                    dqn_last_check = dqn_time
                    dqn_stable = False
                elif check_model_stability(dqn_path, stability_time):
                    if not dqn_stable:
                        status.append("  DQN:  ✅ Training appears complete (stable)")
                        dqn_stable = True
                else:
                    status.append(f"  DQN:  ⏳ Waiting for stability...")
            else:
                status.append("  DQN:  ❌ Model not found")
            
            if ppo_training:
                status.append("  PPO:  🔄 Training...")
            elif ppo_time:
                if ppo_time != ppo_last_check:
                    status.append(f"  PPO:  ✅ Updated at {ppo_time.strftime('%H:%M:%S')}")
                    ppo_last_check = ppo_time
                    ppo_stable = False
                elif check_model_stability(ppo_path, stability_time):
                    if not ppo_stable:
                        status.append("  PPO:  ✅ Training appears complete (stable)")
                        ppo_stable = True
                else:
                    status.append(f"  PPO:  ⏳ Waiting for stability...")
            else:
                status.append("  PPO:  ❌ Model not found")
            
            print("\n".join(status))
            
            # Run diagnostics if both models are stable and training stopped
            if (dqn_stable and ppo_stable and 
                not dqn_training and not ppo_training and 
                not diagnostics_run):
                print("\n" + "="*80)
                print("TRAINING APPEARS COMPLETE!")
                print("Running diagnostics in 5 seconds...")
                print("="*80)
                time.sleep(5)
                run_diagnostics()
                diagnostics_run = True
                
                print("\n" + "="*80)
                print("MONITORING COMPLETE")
                print("="*80)
                print("\nYou can:")
                print("  1. Run full evaluation: python evaluate_and_report.py")
                print("  2. Check training progress: python check_training_progress.py")
                print("  3. Run diagnostics again: python diagnose_model.py --model <path> --algorithm <dqn|ppo>")
                print("="*80)
                break
            
            # Wait before next check
            time.sleep(check_interval)
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
        print("\nCurrent Status:")
        if dqn_stable:
            print("  DQN: Stable")
        if ppo_stable:
            print("  PPO: Stable")
        
        if not diagnostics_run:
            print("\nWould you like to run diagnostics now? (y/n): ", end="")
            try:
                response = input().strip().lower()
                if response == 'y':
                    run_diagnostics()
            except:
                pass

if __name__ == "__main__":
    main()
