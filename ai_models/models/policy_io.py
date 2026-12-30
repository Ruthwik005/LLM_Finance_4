"""Load a trained actor (SAC or TD3) from a policy.pt checkpoint for evaluation and serving (no critics needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ai_models.models.sac_bc import SACActor
from ai_models.models.td3_bc import TD3Actor


def load_actor(path: str | Path, device="cpu"):
    p = Path(path)
    if p.is_dir():
        p = p / "policy.pt"
    ck = torch.load(p, map_location=device, weights_only=False)
    a = ck["arch"]
    cls = SACActor if a["algo"] == "sac" else TD3Actor
    actor = cls(a["embed_dim"], a["hidden"], a["sig_off"], a["news_off"]).to(device)
    actor.load_state_dict(ck["agent"]["actor"])
    actor.eval()
    return actor, ck


@torch.no_grad()
def deterministic_action(actor, algo: str, obs: np.ndarray, device="cpu") -> np.ndarray:
    o = torch.from_numpy(np.atleast_2d(np.asarray(obs, np.float32))).to(device)
    if algo == "sac":
        mu, _ = actor.dist(o)
        return torch.tanh(mu).cpu().numpy()
    return actor(o).cpu().numpy()
