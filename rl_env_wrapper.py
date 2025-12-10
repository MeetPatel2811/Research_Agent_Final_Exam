# rl_env_wrapper.py
"""
Reinforcement Learning Reward Wrapper
-------------------------------------
Fixes:
- Low synthesis quality
- Never synthesizing
- Low action diversity
- Reward hacking (spamming evaluate)
- No intrinsic motivation

Usage:
    from rl_env_wrapper import SynthesisEnvWrapper
    env = SynthesisEnvWrapper(MyEnv(), quality_function)
"""

import gym
import numpy as np
from collections import defaultdict, deque

# Action IDs (you may adjust to match your environment)
SYNTHESIZE = 0
EVALUATE = 1
SEARCH = 2

# Reward tuning parameters
SYNTH_ATTEMPT_REWARD = 0.05
STEP_PENALTY = -0.005
BETA_INTRINSIC = 0.02
ALPHA_QUALITY = 1.0
GAMMA_REPETITION = 0.02


# ----------------------------------------------
# 1. QUALITY FUNCTION — YOU MUST REPLACE THIS
# ----------------------------------------------
def quality_function(generated_text: str, reference_text=None):
    """
    Replace this logic with:
    - ROUGE
    - cosine similarity
    - classifier score
    - your project’s synthesis metric

    For now this is a simple stable placeholder.
    """
    if generated_text is None:
        return 0.0
    return (hash(generated_text) % 100) / 100.0  # fake but deterministic


# ----------------------------------------------
# 2. WRAPPER IMPLEMENTATION
# ----------------------------------------------
class SynthesisEnvWrapper(gym.Wrapper):
    """
    Wraps any environment that outputs:
         info["synthesis_output"] when SYNTHESIZE is selected.

    Adds:
    - reward for synth attempt
    - reward for *good* evaluation (once per synthesis)
    - penalties for repeated evaluate
    - intrinsic exploration reward
    - tracks unique actions, synthesis rate
    """

    def __init__(self, env, quality_fn=quality_function):
        super().__init__(env)
        self.quality_fn = quality_fn

        # Tracking
        self.last_output = None
        self.last_evaluated = False
        self.baseline_quality = 0.5
        self.visit_count = defaultdict(int)
        self.unique_actions = set()
        self.synth_count = 0
        self.history = deque(maxlen=20)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.last_output = None
        self.last_evaluated = False
        self.unique_actions = set()
        self.synth_count = 0
        self.visit_count.clear()
        self.history.clear()
        return obs

    def _hash_state(self, obs):
        return tuple(np.round(obs, 3))

    def step(self, action):
        obs, env_reward, done, info = self.env.step(action)

        reward = 0.0
        self.unique_actions.add(action)
        self.history.append(action)

        # -------------------------------
        # SYNTHESIZE ACTION
        # -------------------------------
        if action == SYNTHESIZE:
            self.last_output = info.get("synthesis_output", None)
            self.last_evaluated = False
            self.synth_count += 1
            reward += SYNTH_ATTEMPT_REWARD

        # -------------------------------
        # EVALUATE ACTION
        # -------------------------------
        elif action == EVALUATE:
            if self.last_output is None:
                reward -= 0.01
            elif self.last_evaluated:
                reward -= GAMMA_REPETITION
            else:
                q = self.quality_fn(self.last_output)
                advantage = q - self.baseline_quality
                reward += ALPHA_QUALITY * advantage
                self.baseline_quality = 0.99 * self.baseline_quality + 0.01 * q
                self.last_evaluated = True

        # -------------------------------
        # SEARCH or OTHER ACTIONS
        # -------------------------------
        else:
            reward += STEP_PENALTY

        # -------------------------------
        # INTRINSIC REWARD
        # -------------------------------
        s_hash = self._hash_state(obs)
        self.visit_count[s_hash] += 1
        intrinsic = 1.0 / np.sqrt(self.visit_count[s_hash])
        reward += BETA_INTRINSIC * intrinsic

        # -------------------------------
        # SEND METADATA FOR LOGGING
        # -------------------------------
        info["unique_action_count"] = len(self.unique_actions)
        info["episode_synth_count"] = self.synth_count
        info["wrapper_reward"] = reward

        return obs, reward, done, info
