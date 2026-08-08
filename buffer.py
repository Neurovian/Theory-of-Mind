"""
Rollout storage for MAPPO-style training with centralized critic.
Stores, per agent-group ("good" or "adv"), per timestep, per agent:
  obs, action, logprob, task_reward, tom_reward, value, done,
  ground-truth belief, and other-agents' ground truth beliefs (for the
  2nd-order ToM intrinsic reward, eq. 8).
"""

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, n_steps, n_agents, obs_dim, global_state_dim, belief_dim, device):
        self.n_steps = n_steps
        self.n_agents = n_agents
        self.device = device

        self.obs = np.zeros((n_steps, n_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((n_steps, n_agents), dtype=np.int64)
        self.logprobs = np.zeros((n_steps, n_agents), dtype=np.float32)
        self.task_rewards = np.zeros((n_steps, n_agents), dtype=np.float32)
        self.tom_rewards = np.zeros((n_steps, n_agents), dtype=np.float32)
        self.values = np.zeros((n_steps, n_agents), dtype=np.float32)
        self.dones = np.zeros((n_steps, n_agents), dtype=np.float32)
        # global state broadcast per-agent so it flattens in lockstep with obs
        self.global_state = np.zeros((n_steps, n_agents, global_state_dim), dtype=np.float32)
        self.gt_belief = np.zeros((n_steps, n_agents, belief_dim), dtype=np.float32)
        self.ptr = 0

    def add(self, t, obs, actions, logprobs, task_rewards, tom_rewards,
            values, dones, global_state, gt_belief):
        self.obs[t] = obs
        self.actions[t] = actions
        self.logprobs[t] = logprobs
        self.task_rewards[t] = task_rewards
        self.tom_rewards[t] = tom_rewards
        self.values[t] = values
        self.dones[t] = dones
        self.global_state[t] = global_state  # (n_agents, global_state_dim), same row repeated
        self.gt_belief[t] = gt_belief

    def compute_returns_and_advantages(self, last_values, gamma, lam, lambda_tom):
        """GAE-Lambda using combined reward r = r_task + lambda * r_tom (eq. 9)."""
        rewards = self.task_rewards + lambda_tom * self.tom_rewards
        advantages = np.zeros_like(rewards)
        last_gae = np.zeros(self.n_agents, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_values = last_values
            else:
                next_values = self.values[t + 1]
            next_nonterminal = 1.0 - self.dones[t]
            delta = rewards[t] + gamma * next_values * next_nonterminal - self.values[t]
            last_gae = delta + gamma * lam * next_nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        self.advantages = advantages
        self.returns = returns

    def get_batches(self, minibatch_size, device):
        T, N = self.n_steps, self.n_agents
        flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=device)
        obs = flat(self.obs)
        actions = torch.as_tensor(self.actions.reshape(-1), device=device)
        logprobs = torch.as_tensor(self.logprobs.reshape(-1), device=device)
        advantages = torch.as_tensor(self.advantages.reshape(-1), device=device)
        returns = torch.as_tensor(self.returns.reshape(-1), device=device)
        gt_belief = flat(self.gt_belief)
        global_state = flat(self.global_state)

        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_total = T * N
        idxs = np.arange(n_total)
        np.random.shuffle(idxs)
        for start in range(0, n_total, minibatch_size):
            mb = idxs[start:start + minibatch_size]
            mb = torch.as_tensor(mb, device=device)
            yield {
                "obs": obs[mb],
                "actions": actions[mb],
                "logprobs": logprobs[mb],
                "advantages": adv_norm[mb],
                "returns": returns[mb],
                "gt_belief": gt_belief[mb],
                "global_state": global_state[mb],
            }
