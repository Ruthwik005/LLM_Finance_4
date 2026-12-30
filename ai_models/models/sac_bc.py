"""Custom SAC with a fading behaviour-cloning term (PROJECT_PLAN 5.5): our own loop because SB3's actor loss is not exposed.

actor loss = (alpha * logp - Q(s, pi(s))) / mean|Q|  +  lambda_t * || tanh(mu(s)) - a_E(s) ||^2
lambda_t decays linearly from lambda0 to 0 over `decay_frac` of the training steps. Dividing by mean|Q| (TD3+BC normalisation) makes
lambda independent of the reward units. Twin critics (each with its OWN fusion trunk), automatic entropy tuning, grad clipping.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ai_models.models.fusion import FusionMLP
from ai_models.models.rl_common import soft_update

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class SACActor(nn.Module):
    def __init__(self, embed_dim, hidden, sig_off, news_off):
        super().__init__()
        self.fusion = FusionMLP(embed_dim, tuple(hidden), sig_off, news_off)
        self.head = nn.Linear(self.fusion.out_dim, 8)

    def dist(self, obs, p_mask=0.0):
        mu, ls = self.head(self.fusion(obs, p_mask)).chunk(2, dim=-1)
        return mu, ls.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs, p_mask=0.0):
        mu, ls = self.dist(obs, p_mask)
        std = ls.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - (2 * (np.log(2) - u - nn.functional.softplus(-2 * u))).sum(-1)
        return a, logp, torch.tanh(mu)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool, device) -> np.ndarray:
        o = torch.from_numpy(np.asarray(obs, np.float32)).to(device)
        a, _, mean = self.sample(o)
        return (mean if deterministic else a).cpu().numpy()


class QNet(nn.Module):
    def __init__(self, embed_dim, hidden, sig_off, news_off, act_dim=4):
        super().__init__()
        self.fusion = FusionMLP(embed_dim, tuple(hidden), sig_off, news_off)
        self.q = nn.Sequential(nn.Linear(self.fusion.out_dim + act_dim, hidden[1]), nn.GELU(), nn.Linear(hidden[1], 1))

    def forward(self, obs, act, p_mask=0.0):
        return self.q(torch.cat([self.fusion(obs, p_mask), act], dim=-1)).squeeze(-1)


class SACBC:
    algo = "sac"

    def __init__(self, embed_dim: int, pc: dict, device, sig_off: bool = False, news_off: bool = True, lr_scale: float = 1.0):
        self.pc, self.device = pc, device
        h = pc["hidden"]
        self.actor = SACActor(embed_dim, h, sig_off, news_off).to(device)
        self.q1, self.q2 = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
        self.q1t, self.q2t = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
        self.q1t.load_state_dict(self.q1.state_dict()); self.q2t.load_state_dict(self.q2.state_dict())
        self.log_alpha = torch.full((1,), float(np.log(pc.get("init_alpha", 0.1))), device=device, requires_grad=True)
        lr = pc["lr"] * lr_scale
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.updates = 0

    def act(self, obs, deterministic=False, noise=0.0):
        return self.actor.act(obs, deterministic, self.device)

    def update(self, batch, bc_lambda: float) -> dict:
        pc = self.pc
        obs, act, rew, nobs, done, exp = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            na, nlogp, _ = self.actor.sample(nobs)
            qt = torch.min(self.q1t(nobs, na), self.q2t(nobs, na)) - alpha * nlogp
            y = rew + pc["gamma"] * (1 - done) * qt
        pm = pc["mask_prob"]
        lq = nn.functional.mse_loss(self.q1(obs, act, pm), y) + nn.functional.mse_loss(self.q2(obs, act, pm), y)
        self.opt_q.zero_grad(set_to_none=True); lq.backward()
        nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), pc["grad_clip"]); self.opt_q.step()
        a_pi, logp, mean_a = self.actor.sample(obs, pm)
        q_pi = torch.min(self.q1(obs, a_pi), self.q2(obs, a_pi))
        qscale = q_pi.abs().mean().detach().clamp(min=1e-2)
        bc = ((mean_a - exp) ** 2).mean()
        la = (alpha * logp - q_pi).mean() / qscale + bc_lambda * bc
        self.opt_a.zero_grad(set_to_none=True); la.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), pc["grad_clip"]); self.opt_a.step()
        lal = -(self.log_alpha * (logp.detach() + pc["target_entropy"]).mean())
        self.opt_alpha.zero_grad(set_to_none=True); lal.backward(); self.opt_alpha.step()
        soft_update(self.q1t, self.q1, pc["tau"]); soft_update(self.q2t, self.q2, pc["tau"])
        self.updates += 1
        # detached 0-d tensors: converted to floats only when logged (no per-update host sync)
        return {"critic_loss": lq.detach(), "actor_loss": la.detach(), "bc_loss": bc.detach(), "alpha": alpha, "q_mean": q_pi.detach().mean()}

    def freeze_fusion(self):
        for m in (self.actor, self.q1, self.q2):
            for p in m.fusion.parameters():
                p.requires_grad_(False)

    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(), "q1t": self.q1t.state_dict(),
                "q2t": self.q2t.state_dict(), "log_alpha": self.log_alpha.detach().cpu(), "opt_a": self.opt_a.state_dict(),
                "opt_q": self.opt_q.state_dict(), "opt_alpha": self.opt_alpha.state_dict(), "updates": self.updates}

    def load(self, st: dict, optimizers: bool = True, critics: bool = True):
        self.actor.load_state_dict(st["actor"])
        if critics:
            for k in ("q1", "q2", "q1t", "q2t"):
                getattr(self, k).load_state_dict(st[k])
            self.log_alpha.data.copy_(st["log_alpha"].to(self.device))
        if optimizers and critics:
            for k in ("opt_a", "opt_q", "opt_alpha"):
                getattr(self, k).load_state_dict(st[k])
            self.updates = st.get("updates", 0)
