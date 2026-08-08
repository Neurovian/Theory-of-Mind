"""
Main training entry point.

Reproduces the ParticleWorld physical-deception experiment (Sec 4-5):
  - trains "good" agents (shared weights) and a single "adversary" agent
  - alternates which group's parameters are updated every `swap_every`
    timesteps (CTDE, Sec 3.3 / Sec 4.2)
  - computes the 2nd-order ToM intrinsic reward (eq. 8-9) on the fly from
    each agent's *own* first-order belief predictions (not ground truth)
  - logs episode returns and belief-prediction accuracy, saves checkpoints
    and a training-curve plot analogous to Figure 3.

Usage:
    python train.py --timesteps 200000 --out runs/exp1
"""

import argparse
import json
import os

import numpy as np
import torch

from config import Config
from environment import ParticleWorldDeception, NUM_ACTIONS
from models import PolicyModel, CentralizedCritic, CLUBVariationalNet
from buffer import RolloutBuffer
from mappo import MAPPOTrainer


def get_global_state(env):
    target_onehot = np.zeros(env.N_land, dtype=np.float32)
    target_onehot[env.target_idx] = 1.0
    gs = np.concatenate([
        env.agent_pos.flatten(),
        env.landmark_pos.flatten(),
        target_onehot,
        env.eta.astype(np.float32),
    ])
    return gs


def tom_intrinsic_reward(all_b, B, self_indices):
    """
    eq (8): r_tom(agent i) = -1/K sum_j MSE(B_i[j], b^(j))
    all_b: (N_agents, belief_dim) numpy, each agent's OWN first-order belief
    B: (n_group, K, belief_dim) numpy, agent's second-order predictions
    self_indices: list of global agent indices for each row of B (in group order)
    Returns: (n_group,) array of intrinsic rewards
    """
    n_group = B.shape[0]
    rewards = np.zeros(n_group, dtype=np.float32)
    n_agents = all_b.shape[0]
    for k in range(n_group):
        i = self_indices[k]
        others = [j for j in range(n_agents) if j != i]
        target = all_b[others]  # (K, belief_dim)
        pred = B[k]             # (K, belief_dim)
        mse = ((pred - target) ** 2).mean()
        rewards[k] = -mse
    return rewards


def main(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)

    env = ParticleWorldDeception(cfg)
    obs_dim_good, obs_dim_adv = env.obs_dims()
    N_good, N_adv, N_agents = env.N_good, env.N_adv, env.N_agents
    belief_dim = cfg.belief_dim
    global_state_dim = 2 * N_agents + 2 * env.N_land + env.N_land + N_good

    # ---------------- build models ----------------
    policy_good = PolicyModel(obs_dim_good, cfg.hidden_dim, cfg.residual_dim,
                               cfg.num_landmarks, cfg.num_good_agents,
                               K_other=N_agents - 1, num_actions=NUM_ACTIONS).to(device)
    policy_adv = PolicyModel(obs_dim_adv, cfg.hidden_dim, cfg.residual_dim,
                              cfg.num_landmarks, cfg.num_good_agents,
                              K_other=N_agents - 1, num_actions=NUM_ACTIONS).to(device)

    critic_good = CentralizedCritic(global_state_dim, cfg.hidden_dim).to(device)
    critic_adv = CentralizedCritic(global_state_dim, cfg.hidden_dim).to(device)

    club_good = CLUBVariationalNet(belief_dim, cfg.residual_dim, cfg.hidden_dim).to(device)
    club_adv = CLUBVariationalNet(belief_dim, cfg.residual_dim, cfg.hidden_dim).to(device)

    trainer_good = MAPPOTrainer(policy_good, critic_good, club_good,
                                 cfg.num_landmarks, cfg.num_good_agents, cfg)
    trainer_adv = MAPPOTrainer(policy_adv, critic_adv, club_adv,
                                cfg.num_landmarks, cfg.num_good_agents, cfg)

    buf_good = RolloutBuffer(cfg.rollout_len, N_good, obs_dim_good, global_state_dim, belief_dim, device)
    buf_adv = RolloutBuffer(cfg.rollout_len, N_adv, obs_dim_adv, global_state_dim, belief_dim, device)

    good_self_idx = list(range(N_good))          # global indices of good agents
    adv_self_idx = [N_good]                        # global index of adversary

    obs, gt_belief = env.reset()
    ep_return_good, ep_return_adv = 0.0, 0.0
    good_returns_log, adv_returns_log = [], []

    total_steps = 0
    rollout_idx = 0

    while total_steps < cfg.total_timesteps:
        # which group is being TRAINED this swap window (Sec 3.3/4.2)
        train_good = (total_steps // cfg.swap_every) % 2 == 0

        for t in range(cfg.rollout_len):
            obs_good_t = torch.as_tensor(obs["good"], dtype=torch.float32, device=device)
            obs_adv_t = torch.as_tensor(obs["adv"], dtype=torch.float32, device=device)

            with torch.no_grad():
                out_good = policy_good(obs_good_t, detach_belief_for_actor=True)
                out_adv = policy_adv(obs_adv_t, detach_belief_for_actor=True)

                dist_good = torch.distributions.Categorical(logits=out_good["logits"])
                dist_adv = torch.distributions.Categorical(logits=out_adv["logits"])
                actions_good = dist_good.sample()
                actions_adv = dist_adv.sample()
                logp_good = dist_good.log_prob(actions_good)
                logp_adv = dist_adv.log_prob(actions_adv)

                gs = get_global_state(env)
                gs_t = torch.as_tensor(gs, dtype=torch.float32, device=device).unsqueeze(0)
                val_good = critic_good(gs_t.expand(N_good, -1)).cpu().numpy()
                val_adv = critic_adv(gs_t.expand(N_adv, -1)).cpu().numpy()

            all_b = np.concatenate([
                out_good["b"].cpu().numpy(),
                out_adv["b"].cpu().numpy(),
            ], axis=0)  # (N_agents, belief_dim)

            tom_good = np.zeros(N_good, dtype=np.float32)
            tom_adv = np.zeros(N_adv, dtype=np.float32)
            if cfg.use_2nd_order_good:
                tom_good = tom_intrinsic_reward(all_b, out_good["B"].cpu().numpy(), good_self_idx)
            if cfg.use_2nd_order_adv:
                tom_adv = tom_intrinsic_reward(all_b, out_adv["B"].cpu().numpy(), adv_self_idx)

            joint_actions = np.concatenate([actions_good.cpu().numpy(), actions_adv.cpu().numpy()])
            next_obs, next_gt_belief, rewards, done, info = env.step(joint_actions)

            buf_good.add(t, obs["good"], actions_good.cpu().numpy(), logp_good.cpu().numpy(),
                         rewards["good"], tom_good, val_good, np.full(N_good, float(done)),
                         np.tile(gs[None, :], (N_good, 1)), gt_belief[:N_good])
            buf_adv.add(t, obs["adv"], actions_adv.cpu().numpy(), logp_adv.cpu().numpy(),
                        rewards["adv"], tom_adv, val_adv, np.full(N_adv, float(done)),
                        np.tile(gs[None, :], (N_adv, 1)), gt_belief[N_good:N_good + N_adv])

            ep_return_good += rewards["good"].sum()
            ep_return_adv += rewards["adv"].sum()

            obs, gt_belief = next_obs, next_gt_belief
            total_steps += 1

            if done:
                good_returns_log.append(ep_return_good)
                adv_returns_log.append(ep_return_adv)
                ep_return_good, ep_return_adv = 0.0, 0.0
                obs, gt_belief = env.reset()

        # ---------------- bootstrap + GAE ----------------
        with torch.no_grad():
            gs = get_global_state(env)
            gs_t = torch.as_tensor(gs, dtype=torch.float32, device=device).unsqueeze(0)
            last_val_good = critic_good(gs_t.expand(N_good, -1)).cpu().numpy()
            last_val_adv = critic_adv(gs_t.expand(N_adv, -1)).cpu().numpy()

        buf_good.compute_returns_and_advantages(last_val_good, cfg.gamma, cfg.gae_lambda, cfg.lambda_tom)
        buf_adv.compute_returns_and_advantages(last_val_adv, cfg.gamma, cfg.gae_lambda, cfg.lambda_tom)

        if train_good:
            stats = trainer_good.update(buf_good)
            group_trained = "good"
        else:
            stats = trainer_adv.update(buf_adv)
            group_trained = "adv"

        rollout_idx += 1
        if rollout_idx % cfg.log_every == 0:
            mean_good = np.mean(good_returns_log[-20:]) if good_returns_log else float("nan")
            mean_adv = np.mean(adv_returns_log[-20:]) if adv_returns_log else float("nan")
            print(f"[step {total_steps:>8}] training={group_trained:4s} "
                  f"good_ret={mean_good:7.3f} adv_ret={mean_adv:7.3f} "
                  f"ppo={stats['ppo_loss']:.3f} belief={stats['belief_loss']:.3f} "
                  f"resid={stats['residual_loss']:.3f} club_nll={stats['club_nll']:.3f}")

        if rollout_idx % cfg.save_every == 0:
            ckpt = {
                "policy_good": policy_good.state_dict(),
                "policy_adv": policy_adv.state_dict(),
                "critic_good": critic_good.state_dict(),
                "critic_adv": critic_adv.state_dict(),
                "step": total_steps,
            }
            torch.save(ckpt, os.path.join(cfg.out_dir, "checkpoint.pt"))
            with open(os.path.join(cfg.out_dir, "returns.json"), "w") as f:
                json.dump({"good": good_returns_log, "adv": adv_returns_log}, f)

    # final save + plot
    torch.save({
        "policy_good": policy_good.state_dict(),
        "policy_adv": policy_adv.state_dict(),
    }, os.path.join(cfg.out_dir, "final.pt"))
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(6, 8))
        axes[0].plot(good_returns_log); axes[0].set_title("Good Agents"); axes[0].set_xlabel("Episode")
        axes[1].plot(adv_returns_log); axes[1].set_title("Adversary"); axes[1].set_xlabel("Episode")
        fig.tight_layout()
        fig.savefig(os.path.join(cfg.out_dir, "training_curves.png"))
    except ImportError:
        pass

    print("Training complete. Checkpoints saved to", cfg.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-2nd-order", action="store_true",
                         help="disable 2nd-order ToM intrinsic reward for good agents (baseline)")
    args = parser.parse_args()

    cfg = Config()
    if args.timesteps is not None:
        cfg.total_timesteps = args.timesteps
    if args.out is not None:
        cfg.out_dir = args.out
    if args.seed is not None:
        cfg.seed = args.seed
    if args.no_2nd_order:
        cfg.use_2nd_order_good = False

    main(cfg)
