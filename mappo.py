"""
MAPPO trainer for a single agent-group (e.g. "good" or "adv"), implementing:

  L_PPO(sigma)      -- eq (5), clipped surrogate PPO objective
  L_belief          -- eq (1), CE on target landmark + MSE on reward coefs
  L_residual(sigma)  -- eq (4), CLUB upper bound on I(B;Z), minimized w.r.t.
                         the policy (residual) parameters
  L_q(theta)         -- eq (3), NLL fit of the variational net q_theta(z|b)
  L_policy = alpha*L_PPO + beta*L_belief + gamma*L_residual   -- eq (6)

A centralized critic (shared, MAPPO-style) is trained with an MSE value loss
against GAE returns computed on the global state.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAPPOTrainer:
    def __init__(self, policy, critic, club_net, num_landmarks, num_good, cfg):
        self.policy = policy
        self.critic = critic
        self.club_net = club_net
        self.num_landmarks = num_landmarks
        self.num_good = num_good
        self.cfg = cfg

        params = list(policy.parameters()) + list(critic.parameters())
        self.policy_optim = torch.optim.Adam(params, lr=cfg.lr_policy)
        self.club_optim = torch.optim.Adam(club_net.parameters(), lr=cfg.lr_variational)

    # ------------------------------------------------------------------
    def belief_loss(self, b_logits, gt_belief):
        """eq (1): CE for the categorical target belief, MSE for the
        continuous reward-coefficient beliefs."""
        target_logits = b_logits[..., :self.num_landmarks]
        coef_logits = b_logits[..., self.num_landmarks:]
        gt_target = gt_belief[..., :self.num_landmarks].argmax(dim=-1)
        gt_coef = gt_belief[..., self.num_landmarks:]

        ce = F.cross_entropy(target_logits, gt_target)
        mse = F.mse_loss(torch.sigmoid(coef_logits), gt_coef)
        return ce + mse

    # ------------------------------------------------------------------
    def update(self, buffer):
        cfg = self.cfg
        stats = {"ppo_loss": 0.0, "belief_loss": 0.0, "residual_loss": 0.0,
                 "value_loss": 0.0, "club_nll": 0.0, "entropy": 0.0, "n": 0}

        for epoch in range(cfg.ppo_epochs):
            for batch in buffer.get_batches(cfg.minibatch_size, cfg.device):
                out = self.policy(batch["obs"], detach_belief_for_actor=True)
                logits = out["logits"]
                dist = torch.distributions.Categorical(logits=logits)
                new_logprobs = dist.log_prob(batch["actions"])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logprobs - batch["logprobs"])
                surr1 = ratio * batch["advantages"]
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * batch["advantages"]
                ppo_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(batch["global_state"])
                value_loss = F.mse_loss(values, batch["returns"])

                b_loss = self.belief_loss(out["b_logits"], batch["gt_belief"])

                z = out["z"]
                b = out["b"].detach()  # residual loss decorrelates z from b;
                # gradient should flow to z (policy/residual params) not to b
                residual_loss = self.club_net.club_upper_bound(z, b)

                total_loss = (cfg.alpha_ppo * (ppo_loss + 0.5 * value_loss - cfg.entropy_coef * entropy)
                              + cfg.beta_belief * b_loss
                              + cfg.gamma_residual * residual_loss)

                self.policy_optim.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.critic.parameters()),
                    cfg.max_grad_norm)
                self.policy_optim.step()

                # --- train the CLUB variational network q_theta(z|b) separately ---
                with torch.no_grad():
                    out2 = self.policy(batch["obs"], detach_belief_for_actor=True)
                    z_detached = out2["z"].detach()
                    b_detached = out2["b"].detach()
                club_nll = self.club_net.nll_loss(z_detached, b_detached)
                self.club_optim.zero_grad()
                club_nll.backward()
                self.club_optim.step()

                stats["ppo_loss"] += ppo_loss.item()
                stats["belief_loss"] += b_loss.item()
                stats["residual_loss"] += residual_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["club_nll"] += club_nll.item()
                stats["entropy"] += entropy.item()
                stats["n"] += 1

        for k in list(stats.keys()):
            if k != "n" and stats["n"] > 0:
                stats[k] /= stats["n"]
        return stats
