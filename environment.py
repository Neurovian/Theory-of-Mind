"""
ParticleWorld: Physical Deception environment (Section 4.1 of the paper),
a variant of the physical-deception task from Lowe et al. (2017) / MPE.

- N landmarks, N green "good" agents, 1 red adversary in a 2D world.
- One landmark is secretly the "target"; neither good agents nor adversary
  are told which one directly.
- Good agents get a joint reward based on (weighted) min distance to the
  target landmark; the adversary is penalized by its distance to the target,
  and rewarded/penalized on episode end depending on which landmark it reaches.

This is a lightweight, dependency-free reimplementation (no PettingZoo/MPE
dependency required) that matches the observation / reward / belief spec
described in the paper closely enough to plug into the ToM training pipeline.
"""

import numpy as np

# discrete action set: no-op, up, down, left, right
ACTIONS = np.array([
    [0.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [-1.0, 0.0],
    [1.0, 0.0],
])
NUM_ACTIONS = len(ACTIONS)


class ParticleWorldDeception:
    """
    Agents are indexed as:
        [0, ..., num_good-1]            -> good (green) agents
        [num_good, ..., num_good]       -> single adversary (red)
    Landmarks are indexed [0, ..., num_landmarks-1].
    """

    def __init__(self, config):
        self.cfg = config
        self.N_land = config.num_landmarks
        self.N_good = config.num_good_agents
        self.N_adv = config.num_adversaries  # assumed == 1
        self.N_agents = self.N_good + self.N_adv
        self.world_size = config.world_size
        self.step_size = config.step_size
        self.max_len = config.max_episode_len
        self.reach_radius = config.reach_radius

        self.adv_idx = self.N_good  # single adversary at the end

        self.rng = np.random.default_rng(config.seed)

        # per-episode state (filled in reset)
        self.landmark_pos = None
        self.agent_pos = None
        self.target_idx = None
        self.eta = None  # reward coefficients for good agents
        self.t = 0

    # ------------------------------------------------------------------
    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.t = 0
        self.landmark_pos = self.rng.uniform(-self.world_size, self.world_size,
                                               size=(self.N_land, 2))
        self.agent_pos = self.rng.uniform(-self.world_size, self.world_size,
                                           size=(self.N_agents, 2))
        self.target_idx = int(self.rng.integers(0, self.N_land))
        self.eta = self.rng.uniform(0.0, 1.0, size=self.N_good)
        return self._get_obs(), self._get_beliefs()

    # ------------------------------------------------------------------
    def _clip(self, pos):
        return np.clip(pos, -self.world_size, self.world_size)

    def step(self, actions):
        """
        actions: array of length N_agents, each in [0, NUM_ACTIONS)
        Returns: obs, beliefs, rewards(dict good/adv arrays), done, info
        """
        self.t += 1
        deltas = ACTIONS[actions] * self.step_size
        self.agent_pos = self._clip(self.agent_pos + deltas)

        target_pos = self.landmark_pos[self.target_idx]

        good_pos = self.agent_pos[:self.N_good]
        adv_pos = self.agent_pos[self.adv_idx]

        d_good_target = np.linalg.norm(good_pos - target_pos[None, :], axis=1)
        min_good_d = d_good_target.min()
        d_adv_target = np.linalg.norm(adv_pos - target_pos)

        # good agents: reward for keeping min distance small (weighted joint
        # incentive) MINUS adversary's distance to target (keep it confused
        # / far away is good for them). eq (10)
        r_good_scalar = -min_good_d + d_adv_target
        good_rewards = self.eta * r_good_scalar  # per-agent scaled contribution

        # adversary: eq (11)
        r_adv = -d_adv_target
        done = False
        # check if adversary reached ANY landmark
        d_adv_landmarks = np.linalg.norm(self.landmark_pos - adv_pos[None, :], axis=1)
        reached = np.where(d_adv_landmarks < self.reach_radius)[0]
        time_frac_left = 1.0 - self.t / self.max_len
        if len(reached) > 0:
            reached_idx = reached[0]
            if reached_idx == self.target_idx:
                r_adv += time_frac_left
            else:
                r_adv -= time_frac_left
            done = True

        if self.t >= self.max_len:
            done = True

        rewards = {"good": good_rewards, "adv": np.array([r_adv])}
        obs = self._get_obs()
        beliefs = self._get_beliefs()
        info = {"target_idx": self.target_idx, "eta": self.eta.copy()}
        return obs, beliefs, rewards, done, info

    # ------------------------------------------------------------------
    def _get_obs(self):
        """
        Returns dict with 'good': (N_good, obs_dim_good) and 'adv': (1, obs_dim_adv)
        Observation = relative landmark positions + relative other-agent positions
        (+ own weighted target-distance signal for good agents).
        """
        obs = {"good": [], "adv": None}
        for i in range(self.N_good):
            rel_land = (self.landmark_pos - self.agent_pos[i]).flatten()
            rel_other = np.delete(self.agent_pos, i, axis=0) - self.agent_pos[i]
            rel_other = rel_other.flatten()
            # own weighted distance signal to the TRUE target (partial info:
            # scalar only, doesn't reveal which landmark it corresponds to)
            target_pos = self.landmark_pos[self.target_idx]
            weighted_sig = np.array([self.eta[i] * np.linalg.norm(
                self.agent_pos[i] - target_pos)])
            o = np.concatenate([rel_land, rel_other, weighted_sig])
            obs["good"].append(o)
        obs["good"] = np.stack(obs["good"], axis=0)

        rel_land_adv = (self.landmark_pos - self.agent_pos[self.adv_idx]).flatten()
        rel_other_adv = (self.agent_pos[:self.N_good] - self.agent_pos[self.adv_idx]).flatten()
        obs["adv"] = np.concatenate([rel_land_adv, rel_other_adv])[None, :]
        return obs

    def obs_dims(self):
        good_dim = 2 * self.N_land + 2 * (self.N_agents - 1) + 1
        adv_dim = 2 * self.N_land + 2 * self.N_good
        return good_dim, adv_dim

    # ------------------------------------------------------------------
    def _get_beliefs(self):
        """
        Ground-truth beliefs used to supervise the belief predictor
        (only used during centralized training):
          - target_belief: one-hot over landmarks
          - reward_coef_belief: eta vector (shared ground truth for all agents)
        Every agent (good + adv) shares the same ground-truth belief target
        vector (they're each trying to infer the same latent env facts).
        """
        target_onehot = np.zeros(self.N_land, dtype=np.float32)
        target_onehot[self.target_idx] = 1.0
        gt_belief = np.concatenate([target_onehot, self.eta.astype(np.float32)])
        # identical ground truth belief vector broadcast per agent
        return np.tile(gt_belief[None, :], (self.N_agents, 1))
