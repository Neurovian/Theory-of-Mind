# Theory of Mind as Intrinsic Motivation for Multi-Agent RL

Implementation of Oguntola, Campbell, Stepputtis & Sycara (2023),
*"Theory of Mind as Intrinsic Motivation for Multi-Agent Reinforcement
Learning"* (arXiv:2307.01158).

## What's implemented

- **`environment.py`** — `ParticleWorldDeception`: the physical-deception
  task (Sec. 4.1): `N` landmarks, `N` good agents, 1 adversary; one landmark
  is secretly the target; good agents are jointly rewarded for staying close
  to it while keeping the adversary confused, the adversary is rewarded for
  finding it.
- **`models.py`** — the policy architecture from **Figure 1**:
  `Preprocessor -> {ResidualNetwork, BeliefPredictor} -> Actor`, plus
  the **CLUB** variational network `q_theta(z|b)` used to minimize
  `I(B;Z)` (Sec 3.1, eq. 2-4), and a centralized critic for MAPPO.
  - `BeliefPredictor` outputs both the 1st-order belief `b` (target
    landmark categorical + reward-coefficient regression) and the
    **2nd-order belief matrix** `B` (eq. 7): each agent's prediction of
    every other agent's belief vector.
- **`buffer.py`** — rollout storage + GAE-lambda advantage estimation using
  the combined reward `r = r_task + lambda * r_tom` (eq. 9).
- **`mappo.py`** — `MAPPOTrainer`: clipped PPO objective (eq. 5), the
  supervised belief loss (eq. 1), the CLUB MI-minimization residual loss
  (eq. 4), and `L_policy = alpha*L_PPO + beta*L_belief + gamma*L_residual`
  (eq. 6). The belief predictor's gradients are cut off from the actor
  (Sec 3.3) so it is only ever trained by the supervised belief loss.
- **`train.py`** — main loop: collects joint rollouts, computes the
  **2nd-order ToM intrinsic reward** (eq. 8) on-the-fly from each agent's
  own (not ground-truth) first-order beliefs, alternates which
  agent-group's parameters are updated every `swap_every` steps (Sec 3.3 /
  4.2, "CTDE"), and logs/plots training curves analogous to Figure 3.
- **`config.py`** — all hyperparameters (`Config` dataclass), matching the
  paper's PPO/MAPPO setup and loss weighting.

## Usage

```bash
pip install -r requirements.txt

# quick smoke test
python train.py --timesteps 5000 --out runs/smoke

# full training run (approximates the paper's 1e7-timestep experiments)
python train.py --timesteps 2000000 --out runs/exp1

# baseline without the 2nd-order ToM intrinsic reward
python train.py --timesteps 2000000 --out runs/baseline --no-2nd-order
```

To reproduce the different rows of **Table 1**, toggle
`use_1st_order_good/adv` and `use_2nd_order_good/adv` in `config.py` (or add
CLI flags analogous to `--no-2nd-order`) and rerun with different `--out`
directories and `--seed` values, then compare `runs/*/returns.json`.

## Notes / simplifications

This is a from-scratch, dependency-light reimplementation of the paper
(no PettingZoo/MPE required) built to match the observation, reward, and
belief specification in Sections 3-4 as closely as possible:

- The environment is a compact custom implementation of the physical
  deception task rather than the original MPE codebase.
- Good agents and the adversary each use a single shared-weight policy
  (parameter sharing within a homogeneous group), consistent with typical
  MAPPO setups.
- The 2nd-order intrinsic reward eq. (8) is computed against each other
  agent's **own current first-order belief prediction** (available to the
  centralized trainer, per Sec. 3.3), not ground truth.
- CLUB (Cheng et al., 2020) is implemented with a diagonal-Gaussian
  variational network and the standard in-batch shuffled-negative estimator
  for `E_{p(b)}E_{p(z)}[log q(z|b)]`.
