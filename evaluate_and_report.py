#!/usr/bin/env python3
"""
Comprehensive evaluation and reporting for both DQN and PPO models.
Generates a detailed results file showing how well both models are performing.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from environment.research_env import ResearchEnvironment
import json
import numpy as np
from collections import Counter
from datetime import datetime

# Action names for reporting
action_names = {0: "Search", 1: "Read", 2: "Evaluate", 3: "Synthesize"}

def evaluate_model_detailed(model, env, algorithm, n_episodes=100):
    """Evaluate a model with detailed statistics."""
    print(f"\nEvaluating {algorithm.upper()}...")
    
    episode_rewards = []
    episode_lengths = []
    synthesis_qualities = []
    sources_visited_list = []
    all_actions = []
    all_action_types = []
    evaluation_counts = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_length = 0
        episode_actions = []
        
        for step in range(50):
            action, _ = model.predict(obs, deterministic=True)
            
            # Decode action
            action_type = int(action) // 100
            source_id = int(action) % 100
            
            all_actions.append(int(action))
            all_action_types.append(action_type)
            episode_actions.append(action_type)
            
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            
            if done or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        synthesis_qualities.append(info.get('synthesis_quality', 0.0))
        sources_visited_list.append(info.get('visited_sources', 0))
        evaluation_counts.append(info.get('evaluation_count', 0))
        
        if (episode + 1) % 20 == 0:
            print(f"  Progress: {episode + 1}/{n_episodes}")
    
    # Calculate action distribution
    action_counts = Counter(all_action_types)
    total_actions = len(all_action_types)
    
    action_distribution = {}
    for action_type in range(4):
        count = action_counts.get(action_type, 0)
        percentage = (count / total_actions * 100) if total_actions > 0 else 0
        action_distribution[action_names[action_type]] = {
            "count": count,
            "percentage": round(percentage, 2)
        }
    
    # Calculate statistics
    results = {
        "algorithm": algorithm.upper(),
        "n_episodes": n_episodes,
        
        # Reward statistics
        "rewards": {
            "mean": float(np.mean(episode_rewards)),
            "std": float(np.std(episode_rewards)),
            "min": float(np.min(episode_rewards)),
            "max": float(np.max(episode_rewards)),
            "median": float(np.median(episode_rewards)),
            "positive_episodes": int(sum(1 for r in episode_rewards if r > 0)),
            "negative_episodes": int(sum(1 for r in episode_rewards if r <= 0))
        },
        
        # Episode length
        "episode_length": {
            "mean": float(np.mean(episode_lengths)),
            "std": float(np.std(episode_lengths))
        },
        
        # Synthesis quality
        "synthesis_quality": {
            "mean": float(np.mean(synthesis_qualities)),
            "std": float(np.std(synthesis_qualities)),
            "min": float(np.min(synthesis_qualities)),
            "max": float(np.max(synthesis_qualities)),
            "episodes_with_synthesis": int(sum(1 for q in synthesis_qualities if q > 0)),
            "episodes_without_synthesis": int(sum(1 for q in synthesis_qualities if q == 0))
        },
        
        # Sources visited
        "sources_visited": {
            "mean": float(np.mean(sources_visited_list)),
            "std": float(np.std(sources_visited_list)),
            "min": int(np.min(sources_visited_list)),
            "max": int(np.max(sources_visited_list))
        },
        
        # Action distribution
        "action_distribution": action_distribution,
        
        # Action diversity
        "action_diversity": {
            "unique_actions": len(set(all_actions)),
            "total_actions": total_actions
        },
        
        # Evaluations
        "evaluations": {
            "mean": float(np.mean(evaluation_counts)),
            "total": int(sum(evaluation_counts))
        }
    }
    
    return results

def check_model_health(results):
    """Check if model is performing well based on validation criteria."""
    checks = {}
    
    # Check 1: Positive rewards
    checks["positive_rewards"] = {
        "passed": results["rewards"]["mean"] > 0,
        "value": results["rewards"]["mean"],
        "threshold": 0,
        "message": f"Mean reward: {results['rewards']['mean']:.2f}"
    }
    
    # Check 2: Synthesis quality
    checks["synthesis_quality"] = {
        "passed": results["synthesis_quality"]["mean"] > 0.3,
        "value": results["synthesis_quality"]["mean"],
        "threshold": 0.3,
        "message": f"Mean synthesis quality: {results['synthesis_quality']['mean']:.3f}"
    }
    
    # Check 3: Performing synthesis
    synth_rate = results["synthesis_quality"]["episodes_with_synthesis"] / results["n_episodes"]
    checks["performing_synthesis"] = {
        "passed": synth_rate > 0.5,
        "value": synth_rate,
        "threshold": 0.5,
        "message": f"Synthesis rate: {synth_rate*100:.1f}%"
    }
    
    # Check 4: Visiting multiple sources
    checks["sources_visited"] = {
        "passed": results["sources_visited"]["mean"] > 3,
        "value": results["sources_visited"]["mean"],
        "threshold": 3,
        "message": f"Mean sources visited: {results['sources_visited']['mean']:.1f}"
    }
    
    # Check 5: Action diversity
    checks["action_diversity"] = {
        "passed": results["action_diversity"]["unique_actions"] > 20,
        "value": results["action_diversity"]["unique_actions"],
        "threshold": 20,
        "message": f"Unique actions: {results['action_diversity']['unique_actions']}"
    }
    
    # Check 6: Not spamming evaluate
    eval_pct = results["action_distribution"].get("Evaluate", {}).get("percentage", 0)
    checks["not_spamming_evaluate"] = {
        "passed": eval_pct < 60,
        "value": eval_pct,
        "threshold": 60,
        "message": f"Evaluate percentage: {eval_pct:.1f}%"
    }
    
    # Overall health score
    passed_checks = sum(1 for check in checks.values() if check["passed"])
    total_checks = len(checks)
    health_score = (passed_checks / total_checks) * 100
    
    checks["overall_health"] = {
        "score": health_score,
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "status": "EXCELLENT" if health_score >= 80 else "GOOD" if health_score >= 60 else "PARTIAL" if health_score >= 40 else "POOR"
    }
    
    return checks

def generate_report(dqn_results, ppo_results, dqn_health, ppo_health):
    """Generate a comprehensive text report."""
    report = []
    report.append("="*80)
    report.append("COMPREHENSIVE MODEL EVALUATION REPORT")
    report.append("="*80)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # DQN Section
    report.append("="*80)
    report.append("DQN MODEL EVALUATION")
    report.append("="*80)
    report.append(f"Episodes Evaluated: {dqn_results['n_episodes']}")
    report.append("")
    
    report.append("Reward Statistics:")
    report.append(f"  Mean:   {dqn_results['rewards']['mean']:8.2f} ± {dqn_results['rewards']['std']:.2f}")
    report.append(f"  Median: {dqn_results['rewards']['median']:8.2f}")
    report.append(f"  Min:    {dqn_results['rewards']['min']:8.2f}")
    report.append(f"  Max:    {dqn_results['rewards']['max']:8.2f}")
    report.append(f"  Positive Episodes: {dqn_results['rewards']['positive_episodes']}/{dqn_results['n_episodes']}")
    report.append("")
    
    report.append("Synthesis Quality:")
    report.append(f"  Mean:   {dqn_results['synthesis_quality']['mean']:8.3f} ± {dqn_results['synthesis_quality']['std']:.3f}")
    report.append(f"  Episodes with Synthesis: {dqn_results['synthesis_quality']['episodes_with_synthesis']}/{dqn_results['n_episodes']}")
    report.append("")
    
    report.append("Sources Visited:")
    report.append(f"  Mean:   {dqn_results['sources_visited']['mean']:8.1f} ± {dqn_results['sources_visited']['std']:.1f}")
    report.append("")
    
    report.append("Action Distribution:")
    for action_name, dist in dqn_results['action_distribution'].items():
        report.append(f"  {action_name:12s}: {dist['count']:4d} ({dist['percentage']:5.1f}%)")
    report.append("")
    
    report.append("DQN Health Checks:")
    for check_name, check in dqn_health.items():
        if check_name != "overall_health":
            status = "✅ PASSED" if check["passed"] else "❌ FAILED"
            report.append(f"  {status}: {check['message']}")
    report.append("")
    report.append(f"Overall Health: {dqn_health['overall_health']['status']} ({dqn_health['overall_health']['score']:.0f}% - {dqn_health['overall_health']['passed_checks']}/{dqn_health['overall_health']['total_checks']} checks passed)")
    report.append("")
    
    # PPO Section
    report.append("="*80)
    report.append("PPO MODEL EVALUATION")
    report.append("="*80)
    report.append(f"Episodes Evaluated: {ppo_results['n_episodes']}")
    report.append("")
    
    report.append("Reward Statistics:")
    report.append(f"  Mean:   {ppo_results['rewards']['mean']:8.2f} ± {ppo_results['rewards']['std']:.2f}")
    report.append(f"  Median: {ppo_results['rewards']['median']:8.2f}")
    report.append(f"  Min:    {ppo_results['rewards']['min']:8.2f}")
    report.append(f"  Max:    {ppo_results['rewards']['max']:8.2f}")
    report.append(f"  Positive Episodes: {ppo_results['rewards']['positive_episodes']}/{ppo_results['n_episodes']}")
    report.append("")
    
    report.append("Synthesis Quality:")
    report.append(f"  Mean:   {ppo_results['synthesis_quality']['mean']:8.3f} ± {ppo_results['synthesis_quality']['std']:.3f}")
    report.append(f"  Episodes with Synthesis: {ppo_results['synthesis_quality']['episodes_with_synthesis']}/{ppo_results['n_episodes']}")
    report.append("")
    
    report.append("Sources Visited:")
    report.append(f"  Mean:   {ppo_results['sources_visited']['mean']:8.1f} ± {ppo_results['sources_visited']['std']:.1f}")
    report.append("")
    
    report.append("Action Distribution:")
    for action_name, dist in ppo_results['action_distribution'].items():
        report.append(f"  {action_name:12s}: {dist['count']:4d} ({dist['percentage']:5.1f}%)")
    report.append("")
    
    report.append("PPO Health Checks:")
    for check_name, check in ppo_health.items():
        if check_name != "overall_health":
            status = "✅ PASSED" if check["passed"] else "❌ FAILED"
            report.append(f"  {status}: {check['message']}")
    report.append("")
    report.append(f"Overall Health: {ppo_health['overall_health']['status']} ({ppo_health['overall_health']['score']:.0f}% - {ppo_health['overall_health']['passed_checks']}/{ppo_health['overall_health']['total_checks']} checks passed)")
    report.append("")
    
    # Comparison Section
    report.append("="*80)
    report.append("COMPARISON")
    report.append("="*80)
    
    dqn_score = dqn_health['overall_health']['score']
    ppo_score = ppo_health['overall_health']['score']
    
    report.append(f"DQN Health Score: {dqn_score:.0f}%")
    report.append(f"PPO Health Score: {ppo_score:.0f}%")
    report.append("")
    
    if dqn_score > ppo_score:
        winner = "DQN"
        diff = dqn_score - ppo_score
    elif ppo_score > dqn_score:
        winner = "PPO"
        diff = ppo_score - dqn_score
    else:
        winner = "TIE"
        diff = 0
    
    report.append(f"🏆 Winner: {winner} (by {diff:.0f} percentage points)")
    report.append("")
    
    report.append("Reward Comparison:")
    report.append(f"  DQN Mean Reward: {dqn_results['rewards']['mean']:.2f}")
    report.append(f"  PPO Mean Reward: {ppo_results['rewards']['mean']:.2f}")
    report.append("")
    
    report.append("Synthesis Quality Comparison:")
    report.append(f"  DQN Mean Quality: {dqn_results['synthesis_quality']['mean']:.3f}")
    report.append(f"  PPO Mean Quality: {ppo_results['synthesis_quality']['mean']:.3f}")
    report.append("")
    
    report.append("="*80)
    report.append("VERDICT")
    report.append("="*80)
    
    if dqn_score >= 80 and ppo_score >= 80:
        report.append("🎉 EXCELLENT: Both models are performing very well!")
    elif dqn_score >= 60 and ppo_score >= 60:
        report.append("✅ GOOD: Both models are performing well, with room for improvement.")
    elif dqn_score >= 40 or ppo_score >= 40:
        report.append("⚠️  PARTIAL: At least one model is partially learning.")
    else:
        report.append("❌ POOR: Both models need significant improvement.")
    
    report.append("="*80)
    
    return "\n".join(report)

def main():
    """Main evaluation function."""
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    print("This will evaluate both DQN and PPO models and generate a detailed report.")
    print("")
    
    # Create evaluation environment
    eval_env = ResearchEnvironment(num_sources=100, num_topics=10, max_steps=50, seed=999)
    
    results = {}
    health_checks = {}
    
    # Evaluate DQN
    try:
        print("\nLoading DQN model...")
        dqn_model = DQN.load("checkpoints/dqn_final_best/best_model.zip")
        dqn_results = evaluate_model_detailed(dqn_model, eval_env, "dqn", n_episodes=100)
        dqn_health = check_model_health(dqn_results)
        results["dqn"] = dqn_results
        health_checks["dqn"] = dqn_health
        print("✅ DQN evaluation complete")
    except Exception as e:
        print(f"❌ DQN evaluation failed: {e}")
        results["dqn"] = None
        health_checks["dqn"] = None
    
    # Evaluate PPO
    try:
        print("\nLoading PPO model...")
        ppo_model = PPO.load("checkpoints/ppo_final_best/best_model.zip")
        ppo_results = evaluate_model_detailed(ppo_model, eval_env, "ppo", n_episodes=100)
        ppo_health = check_model_health(ppo_results)
        results["ppo"] = ppo_results
        health_checks["ppo"] = ppo_health
        print("✅ PPO evaluation complete")
    except Exception as e:
        print(f"❌ PPO evaluation failed: {e}")
        results["ppo"] = None
        health_checks["ppo"] = None
    
    # Generate report
    if results["dqn"] and results["ppo"]:
        report = generate_report(
            results["dqn"], 
            results["ppo"],
            health_checks["dqn"],
            health_checks["ppo"]
        )
        
        # Save text report
        report_path = Path("results/comprehensive_evaluation_report.txt")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            f.write(report)
        
        print("\n" + report)
        print(f"\n✅ Report saved to: {report_path}")
        
        # Save JSON results
        json_results = {
            "timestamp": datetime.now().isoformat(),
            "dqn": {
                "results": results["dqn"],
                "health_checks": health_checks["dqn"]
            },
            "ppo": {
                "results": results["ppo"],
                "health_checks": health_checks["ppo"]
            }
        }
        
        json_path = Path("results/comprehensive_evaluation_results.json")
        with open(json_path, "w") as f:
            json.dump(json_results, f, indent=2)
        
        print(f"✅ JSON results saved to: {json_path}")
    else:
        print("\n❌ Could not generate report - one or both models failed to evaluate")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    main()
