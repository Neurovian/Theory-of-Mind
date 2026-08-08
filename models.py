"""
Network architecture implementing Figure 1 of the paper:

    observation -> Preprocessor -> { Residual Network -> z
                                    { Belief Predictor  -> (b, B_2nd)
    (b, z) -> Actor -> action

Plus:
  - a variational network q_theta(z|b) used for the CLUB contrastive
    log-ratio upper bound on mutual information I(B;Z)  (Cheng et al., 2020)
  - a centralized critic (MAPPO-style) that maps global state -> value
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, out_dim, hidden_dim, n_hidden=1):
    layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class Preprocessor(nn.Module):
    def __init__(self, obs_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class ResidualNetwork(nn.Module):
    """r(x) = z -- compressed residual representation of the input."""

    def __init__(self, hidden_dim, residual_dim):
        super().__init__()
        self.net = mlp(hidden_dim, residual_dim, hidden_dim, n_hidden=1)

    def forward(self, h):
        return self.net(h)


class BeliefPredictor(nn.Module):
    """
    Produces:
      - b: 1st-order belief vector = [target_logits (num_landmarks),
                                       reward_coef (num_good, in [0,1])]
      - B: 2nd-order belief matrix, prediction of every OTHER agent's belief
           vector, shape (K, belief_dim), via eq. (7): B = [b + f(x)_i]_{i=1}^K
    """

    def __init__(self, hidden_dim, num_landmarks, num_good, K_other):
        super().__init__()
        self.num_landmarks = num_landmarks
        self.num_good = num_good
        self.belief_dim = num_landmarks + num_good
        self.K_other = K_other

        self.belief_head = mlp(hidden_dim, self.belief_dim, hidden_dim, n_hidden=1)
        # f(x): produces a per-other-agent additive offset used in eq (7)
        self.second_order_head = mlp(hidden_dim, K_other * self.belief_dim,
                                      hidden_dim, n_hidden=1)

    def forward(self, h):
        raw = self.belief_head(h)
        target_logits = raw[..., :self.num_landmarks]
        coef_raw = raw[..., self.num_landmarks:]
        target_probs = F.softmax(target_logits, dim=-1)
        coef_probs = torch.sigmoid(coef_raw)
        b = torch.cat([target_probs, coef_probs], dim=-1)          # (batch, belief_dim)
        b_logits = torch.cat([target_logits, coef_raw], dim=-1)     # pre-activation, for CE/MSE loss

        offsets = self.second_order_head(h)
        offsets = offsets.view(*h.shape[:-1], self.K_other, self.belief_dim)
        B = b.unsqueeze(-2) + offsets                                # eq (7): (batch, K, belief_dim)
        return b, b_logits, B


class Actor(nn.Module):
    def __init__(self, belief_dim, residual_dim, hidden_dim, num_actions):
        super().__init__()
        self.net = mlp(belief_dim + residual_dim, num_actions, hidden_dim, n_hidden=1)

    def forward(self, b, z):
        x = torch.cat([b, z], dim=-1)
        return self.net(x)  # logits


class CentralizedCritic(nn.Module):
    """Centralized value function over the (concatenated) global state,
    as used in MAPPO / CTDE."""

    def __init__(self, global_state_dim, hidden_dim):
        super().__init__()
        self.net = mlp(global_state_dim, 1, hidden_dim, n_hidden=2)

    def forward(self, s):
        return self.net(s).squeeze(-1)


class CLUBVariationalNet(nn.Module):
    """
    q_theta(z|b): variational Gaussian approximation to p_sigma(z|b),
    used for the CLUB contrastive log-ratio MI upper bound (eq. 2-4).
    """

    def __init__(self, belief_dim, residual_dim, hidden_dim):
        super().__init__()
        self.mu_net = mlp(belief_dim, residual_dim, hidden_dim, n_hidden=1)
        self.logvar_net = mlp(belief_dim, residual_dim, hidden_dim, n_hidden=1)

    def forward(self, b):
        mu = self.mu_net(b)
        logvar = self.logvar_net(b).clamp(-10, 10)
        return mu, logvar

    def log_prob(self, z, b):
        mu, logvar = self.forward(b)
        var = logvar.exp()
        log_p = -0.5 * (((z - mu) ** 2) / var + logvar + torch.log(
            torch.tensor(2 * torch.pi, device=z.device)))
        return log_p.sum(dim=-1)  # (batch,)

    def nll_loss(self, z, b):
        """L_q(theta) = -E[log q_theta(z|b)]   (eq. 3)"""
        return -self.log_prob(z, b).mean()

    def club_upper_bound(self, z, b):
        """
        Contrastive log-ratio upper bound on I(B;Z) (Cheng et al., 2020), eq (4):
            L_residual = E_{p(b,z)}[log q(z|b)] - E_p(b)E_p(z)[log q(z|b)]
        Approximated in-batch by comparing each (b_i, z_i) pair against
        shuffled negatives (b_i, z_j).
        """
        batch_size = z.shape[0]
        pos = self.log_prob(z, b)  # log q(z_i | b_i)
        idx = torch.randperm(batch_size, device=z.device)
        neg = self.log_prob(z[idx], b)  # log q(z_j | b_i), i.e. E_p(z) approx
        return (pos - neg).mean()


class PolicyModel(nn.Module):
    """Full policy for a single agent (shared architecture for good/adv,
    different instances/weights per role)."""

    def __init__(self, obs_dim, hidden_dim, residual_dim, num_landmarks,
                 num_good, K_other, num_actions):
        super().__init__()
        self.preprocessor = Preprocessor(obs_dim, hidden_dim)
        self.residual_net = ResidualNetwork(hidden_dim, residual_dim)
        self.belief_net = BeliefPredictor(hidden_dim, num_landmarks, num_good, K_other)
        belief_dim = num_landmarks + num_good
        self.actor = Actor(belief_dim, residual_dim, hidden_dim, num_actions)
        self.belief_dim = belief_dim
        self.residual_dim = residual_dim

    def forward(self, obs, detach_belief_for_actor=True):
        h = self.preprocessor(obs)
        z = self.residual_net(h)
        b, b_logits, B = self.belief_net(h)
        # Sec 3.3: the 1st-order belief predictor is updated ONLY from the
        # supervised belief loss, never from policy/task gradients. We
        # therefore detach b before it is consumed by the actor.
        actor_b = b.detach() if detach_belief_for_actor else b
        logits = self.actor(actor_b, z)
        return {"logits": logits, "b": b, "b_logits": b_logits, "B": B, "z": z}
