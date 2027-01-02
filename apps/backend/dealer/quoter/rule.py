"""Rule quoters (same signature as the model quoter). All outputs in basis points of mid.

FOIC: fixed offset around mid, inventory-constrained by the risk layer (sizes), no skew.
LTIIC: linear-in-inventory skew of the centre plus a volatility-aware half-spread.
"""
from __future__ import annotations


class RuleQuoter:
    def __init__(self, variant: str = "ltiic", base_half_spread_bp: float = 2.0, max_skew_bp: float = 5.0):
        self.variant = variant
        self.name = f"rule-{variant}-v1"
        self.version = f"rule-{variant}-v1"
        self.base = base_half_spread_bp
        self.max_skew = max_skew_bp

    def predict(self, state: dict) -> dict:
        spread_bp = float(state.get("spread_bp", 0.0))
        if self.variant == "foic":
            hs = max(self.base, 0.5 * spread_bp + 0.5)
            return {"center_bp": 0.0, "half_spread_bp": hs, "bid_split": 0.4, "ask_split": 0.4}
        vol = float(state.get("vol_1m_bp", 0.0))
        hs = max(self.base, 0.55 * spread_bp + 0.5) + 0.12 * min(vol, 30.0)
        inv = float(state.get("inventory_norm", 0.0))
        tgt = float(state.get("target_norm", 0.3))
        # above target -> shift both quotes down (cheaper asks, lower bids) to shed stock; below -> up
        if inv >= tgt:
            dev = (inv - tgt) / max(1e-9, 1.0 - tgt)
        else:
            dev = (inv - tgt) / max(1e-9, tgt)
        center = -max(-1.0, min(1.0, dev)) * self.max_skew
        if self.variant == "adaptive":
            # vol is bp per sqrt(minute), gamma is inverse bp per normalised inventory.
            # Reservation offset in bp. Defaults are experimental, not fitted.
            from ..config import settings
            flow = abs(state["flow_imbalance_10s"])
            depth = state["top_depth_units"]
            hs += min(2., 1/(1+depth)) + .5*flow + .5*abs(dev)
            reservation = settings.gamma * dev * vol**2 * settings.horizon_min
            center = max(-self.max_skew, min(self.max_skew, center - reservation))
        # tiny, bounded microstructure lean from imbalance
        center += max(-0.5, min(0.5, 0.3 * float(state.get("imbalance", 0.0))))
        return {"center_bp": center, "half_spread_bp": hs, "bid_split": 0.4, "ask_split": 0.4}
