"""Dealer-mode go/no-go gate (PROJECT_PLAN 5.6): may the learned policy quote live users?

    python -m ai_models.evaluate.dealer_gate --config fast_smoke.yaml --policy policy_scratch [--model-dir artifacts/models/<name>]
Synthetic dealer-flow simulator on TEST days: Poisson arrivals, log-normal sizes, price-sensitive participation, N seeds. The GATE scenario has
no informed users (non-circular). A second scenario with 30% informed users who use the FUTURE by construction is reported for information only.
PASS iff (i) mean episode P&L >= tuned LTIIC (neutral flow), (ii) max drawdown <= 1.25 x LTIIC, (iii) fallback rate < 1% (needs --model-dir).
If it fails (or fallback is unmeasured) the app should ship the rule quoter and keep the model as a research result.
"""
from __future__ import annotations

import argparse

import numpy as np

from ai_models.common import add_common_args, config_from_args, read_json, run_dir, seed_everything, set_threads, write_json
from ai_models.env.data import EnvData
from ai_models.env.mm_env import VecMMEnv
from ai_models.evaluate.metrics import episode_metrics, rollout
from ai_models.evaluate.run_ladder import pick_starts
from ai_models.models.experts import ltiic_actions
from ai_models.models.policy_io import deterministic_action, load_actor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--policy", default="policy")
    ap.add_argument("--encoder", default="encoder")
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args()
    cfg = config_from_args(a)
    seed_everything(cfg["seed"]); set_threads(cfg)
    tick = cfg["data"]["tick_size"]
    data = EnvData(cfg, "test", a.encoder)
    starts = pick_starts(data, cfg["evaluate"]["episodes"])
    actor, ck = load_actor(run_dir(cfg, a.policy, create=False) / "policy.pt")
    ex = read_json(run_dir(cfg, "eval", create=False) / "expert_params.json")["ltiic"]
    env_cfg = dict(cfg["env"]); env_cfg["inv_threshold_frac"] = ex["d"]
    fb = None
    if a.model_dir:
        from ai_models.serving.selfcheck import check
        fb = check(a.model_dir, cfg, 300)["fallback_rate"]
    scen = {}
    # Scenario "neutral" (informed_frac = 0) is the GATE: users have no information about the future, so a pass cannot come from the simulator
    # handing the model an edge. Scenario "informed" is the original circular simulator (informed users peek at the future) and is INFORMATIONAL only.
    for sname, inf in (("neutral", 0.0), ("informed_circular", cfg["env"]["dealer_flow"]["informed_frac"])):
        pol_cfg = dict(cfg["env"]); pol_cfg["dealer_flow"] = {**cfg["env"]["dealer_flow"], "informed_frac": inf}
        ltc_cfg = dict(pol_cfg); ltc_cfg["inv_threshold_frac"] = ex["d"]
        res = {"policy": [], "ltiic": []}
        for seed in range(cfg["evaluate"]["dealer_gate_seeds"]):
            e1 = VecMMEnv(data, pol_cfg, tick, len(starts), 1000 + seed, ck["meta"]["use_signals"], ck["meta"]["use_news"], fill_mode="dealer_flow", auto_reset=False)
            m1 = episode_metrics(rollout(e1, lambda o: deterministic_action(actor, ck["arch"]["algo"], o), starts), data, tick, cfg["env"]["n_ref"])
            e2 = VecMMEnv(data, ltc_cfg, tick, len(starts), 1000 + seed, True, False, fill_mode="dealer_flow", auto_reset=False)
            m2 = episode_metrics(rollout(e2, lambda o: ltiic_actions(e2.raw(), ex, ltc_cfg, tick), starts), data, tick, cfg["env"]["n_ref"])
            res["policy"].append((m1["EPnL_mean"], m1["max_drawdown"])); res["ltiic"].append((m2["EPnL_mean"], m2["max_drawdown"]))
        p, l = np.asarray(res["policy"]), np.asarray(res["ltiic"])
        scen[sname] = {"policy_mean_EPnL": float(p[:, 0].mean()), "ltiic_mean_EPnL": float(l[:, 0].mean()),
                       "policy_mean_maxDD": float(p[:, 1].mean()), "ltiic_mean_maxDD": float(l[:, 1].mean()), "seeds": len(p)}
    g = scen["neutral"]
    crit = {"pnl_ge_ltiic_neutral_flow": bool(g["policy_mean_EPnL"] >= g["ltiic_mean_EPnL"]),
            "drawdown_le_1.25x_ltiic_neutral_flow": bool(g["policy_mean_maxDD"] <= 1.25 * max(g["ltiic_mean_maxDD"], 1e-9)),
            "fallback_rate_lt_1pct": None if fb is None else bool(fb < 0.01)}
    gate = {"pass": bool(all(v is True for v in crit.values())), "criteria": crit, "scenarios": scen, "fallback_rate": fb,
            "policy_mean_EPnL": g["policy_mean_EPnL"], "ltiic_mean_EPnL": g["ltiic_mean_EPnL"],
            "policy_mean_maxDD": g["policy_mean_maxDD"], "ltiic_mean_maxDD": g["ltiic_mean_maxDD"], "seeds": g["seeds"],
            "synthetic_data": read_json(run_dir(cfg, "features", create=False) / "features.json")["synthetic"],
            "caveat": "Gate uses a synthetic dealer-flow simulator with UNINFORMED users (no future information, so the gate is not circular); "
                      "the informed_circular scenario peeks at the future by construction and is informational only. Unmeasured fallback counts as not passed."}
    write_json(run_dir(cfg, "eval") / "dealer_gate.json", gate)
    print(("GATE PASS" if gate["pass"] else "GATE FAIL"), gate)


if __name__ == "__main__":
    main()
