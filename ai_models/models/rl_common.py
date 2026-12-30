"""Replay buffer, soft target updates, deterministic quick evaluation shared by SAC+BC and TD3+BC."""
from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int = 4):
        self.cap, self.n, self.pos = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.nobs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.exp = np.zeros((capacity, act_dim), np.float32)       # expert action a_E(s) for behaviour cloning
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)                  # true terminals only (time-limit truncation is NOT terminal)

    def add(self, obs, act, rew, nobs, done, exp):
        k = len(obs)
        idx = (self.pos + np.arange(k)) % self.cap
        self.obs[idx], self.act[idx], self.rew[idx], self.nobs[idx], self.done[idx], self.exp[idx] = obs, act, rew, nobs, done, exp
        self.pos = (self.pos + k) % self.cap
        self.n = min(self.cap, self.n + k)

    def sample(self, bs: int, rng: np.random.Generator, device) -> tuple[torch.Tensor, ...]:
        i = rng.integers(0, self.n, bs)
        t = lambda a: torch.from_numpy(a[i]).to(device)  # noqa: E731
        return t(self.obs), t(self.act), t(self.rew), t(self.nobs), t(self.done), t(self.exp)


def soft_update(target, source, tau: float) -> None:
    """Polyak averaging theta_t <- (1-tau) theta_t + tau theta with fused foreach ops (about 3x faster than a Python loop)."""
    with torch.no_grad():
        tp, sp = list(target.parameters()), list(source.parameters())
        torch._foreach_mul_(tp, 1.0 - tau)
        torch._foreach_add_(tp, sp, alpha=tau)


def quick_eval(env, act_fn, starts: np.ndarray) -> dict:
    """Run one deterministic episode per env from fixed starts; returns mean episode return (bp of N_ref) and mean |z|/Zmax."""
    env.auto_reset = False
    obs = env.reset(starts)
    tot = np.zeros(env.n)
    zabs = np.zeros(env.n)
    for _ in range(env.T):
        obs_next, r, done, info = env.step(act_fn(obs))
        tot += r
        zabs += np.abs(info["z"]) / env.zmax
        obs = obs_next
    return {"return_mean": float(tot.mean()), "return_std": float(tot.std()), "abs_inv_mean": float((zabs / env.T).mean())}
