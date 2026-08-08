"""
Hyperparameters and configuration for:
"Theory of Mind as Intrinsic Motivation for Multi-Agent Reinforcement Learning"
(Oguntola et al., 2023) -- ParticleWorld physical-deception reproduction.
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    # ---------------- Environment ----------------
    num_landmarks: int = 2          # N landmarks (== N good agents)
    num_good_agents: int = 2        # N good agents
    num_adversaries: int = 1        # single red adversary
    world_size: float = 1.0         # positions in [-world_size, world_size]
    step_size: float = 0.1          # movement per discrete action
    max_episode_len: int = 50
    reach_radius: float = 0.1       # distance counted as "reaching" a landmark

    # ---------------- Beliefs ----------------
    # belief = [target_belief (num_landmarks, categorical/softmax)]
    #        + [reward_coef_belief (num_good_agents, continuous in [0,1])]
    belief_dim: int = field(init=False)

    # ---------------- Network ----------------
    hidden_dim: int = 128
    residual_dim: int = 32

    # ---------------- PPO / MAPPO ----------------
    lr_policy: float = 3e-4
    lr_variational: float = 3e-4
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    minibatch_size: int = 256
    rollout_len: int = 1000          # env steps collected per policy update
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.01

    # ---------------- Loss weighting (eq. 6) ----------------
    alpha_ppo: float = 1.0
    beta_belief: float = 1.0
    gamma_residual: float = 0.1      # weight on CLUB MI-minimization term

    # ---------------- Intrinsic (2nd order ToM) reward, eq. 8-9 ----------------
    use_2nd_order_good: bool = True
    use_2nd_order_adv: bool = False
    lambda_tom: float = 0.5

    # ---------------- Belief configuration toggles ----------------
    use_1st_order_good: bool = True
    use_1st_order_adv: bool = True

    # ---------------- Training schedule ----------------
    total_timesteps: int = 2_000_000
    swap_every: int = 100_000        # alternate optimizing good/adv policies
    seed: int = 0
    device: str = "cpu"

    # ---------------- Logging ----------------
    log_every: int = 5               # rollouts
    save_every: int = 50             # rollouts
    out_dir: str = "runs/exp1"

    def __post_init__(self):
        self.belief_dim = self.num_landmarks + self.num_good_agents
