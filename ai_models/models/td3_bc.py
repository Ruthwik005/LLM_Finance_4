"""TD3 + behaviour cloning ("IMM-lite" baseline E1). Same fusion nets/buffer as SAC+BC, deterministic tanh actor.
actor loss = -Q1(s, pi(s)) / mean|Q| + lambda_t * || pi(s) - a_E(s) ||^2   (updated every `policy_delay` critic updates)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ai_models.models.fusion import FusionMLP
from ai_models.models.rl_common import soft_update
from ai_models.models.sac_bc import QNet


class TD3Actor(nn.Module):
    def __init__(self, embed_dim, hidden, sig_off, news_off):
        super().__init__()
        self.fusion = FusionMLP(embed_dim, tuple(hidden), sig_off, news_off)
        self.head = nn.Linear(self.fusion.out_dim, 4)

    def forward(self, obs, p_mask=0.0):
        return torch.tanh(self.head(self.fusion(obs, p_mask)))


class TD3BC:
    algo = "td3"

    def __init__(self, embed_dim: int, pc: dict, device, sig_off: bool = False, news_off: bool = True, lr_scale: float = 1.0):
        self.pc, self.device = pc, device
        h = pc["hidden"]
        self.actor, self.actor_t = TD3Actor(embed_dim, h, sig_off, news_off).to(device), TD3Actor(embed_dim, h, sig_off, news_off).to(device)
        self.q1, self.q2 = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
        self.q1t, self.q2t = QNet(embed_dim, h, sig_off, news_off).to(device), QNet(embed_dim, h, sig_off, news_off).to(device)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.q1t.load_state_dict(self.q1.state_dict()); self.q2t.load_state_dict(self.q2.state_dict())
        lr = pc["lr"] * lr_scale
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.updates = 0
        self._last = {"actor_loss": 0.0, "bc_loss": 0.0}

    @torch.no_grad()
    def act(self, obs, deterministic=False, noise=None):
        a = self.actor(torch.from_numpy(np.asarray(obs, np.float32)).to(self.device)).cpu().numpy()
        if not deterministic:
            a = np.clip(a + (self.pc["explore_noise"] if noise is None else noise) * np.random.standard_normal(a.shape), -1, 1)
        return a

    def update(self, batch, bc_lambda: float) -> dict:
        pc = self.pc
        obs, act, rew, nobs, done, exp = batch
        with torch.no_grad():
            eps = (torch.randn_like(act) * pc["policy_noise"]).clamp(-pc["noise_clip"], pc["noise_clip"])
            na = (self.actor_t(nobs) + eps).clamp(-1, 1)
            y = rew + pc["gamma"] * (1 - done) * torch.min(self.q1t(nobs, na), self.q2t(nobs, na))
        pm = pc["mask_prob"]
        lq = nn.functional.mse_loss(self.q1(obs, act, pm), y) + nn.functional.mse_loss(self.q2(obs, act, pm), y)
        self.opt_q.zero_grad(set_to_none=True); lq.backward()
        nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), pc["grad_clip"]); self.opt_q.step()
        self.updates += 1
        if self.updates % pc["policy_delay"] == 0:
            a_pi = self.actor(obs, pm)
            q_pi = self.q1(obs, a_pi)
            qscale = q_pi.abs().mean().detach().clamp(min=1e-2)
            bc = ((a_pi - exp) ** 2).mean()
            la = -q_pi.mean() / qscale + bc_lambda * bc
            self.opt_a.zero_grad(set_to_none=True); la.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), pc["grad_clip"]); self.opt_a.step()
            for t, s in ((self.actor_t, self.actor), (self.q1t, self.q1), (self.q2t, self.q2)):
                soft_update(t, s, pc["tau"])
            self._last = {"actor_loss": la.detach(), "bc_loss": bc.detach(), "q_mean": q_pi.detach().mean()}
        return {"critic_loss": lq.detach(), "alpha": 0.0, **self._last}

    def freeze_fusion(self):
        for m in (self.actor, self.q1, self.q2):
            for p in m.fusion.parameters():
                p.requires_grad_(False)

    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "actor_t": self.actor_t.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                "q1t": self.q1t.state_dict(), "q2t": self.q2t.state_dict(), "opt_a": self.opt_a.state_dict(),
                "opt_q": self.opt_q.state_dict(), "updates": self.updates}

    def load(self, st: dict, optimizers: bool = True, critics: bool = True):
        self.actor.load_state_dict(st["actor"])
        if "actor_t" in st:
            self.actor_t.load_state_dict(st["actor_t"])
        if critics:
            for k in ("q1", "q2", "q1t", "q2t"):
                getattr(self, k).load_state_dict(st[k])
        if optimizers and critics:
            self.opt_a.load_state_dict(st["opt_a"]); self.opt_q.load_state_dict(st["opt_q"]); self.updates = st.get("updates", 0)
