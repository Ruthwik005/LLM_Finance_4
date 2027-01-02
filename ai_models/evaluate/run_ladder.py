"""E0-E5 evaluation: tune rule experts on VAL (PnLMAP), then evaluate rules + learned policies on TEST under both fill modes.

    python -m ai_models.evaluate.run_ladder --config fast_smoke.yaml --policies scratch=policy_scratch finetune=policy_finetune
Each `--policies label=dir[:encoder_dir]` is a directory under the run dir with policy.pt (encoder_dir defaults to `encoder`).
Writes <run>/eval/{expert_params.json, results.json, report.md}. Rule experts are the floor (E0); a learned policy that beats them
by a lot with a smooth equity curve is a LEAKAGE SUSPECT (plan 5.5 stop rule a).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from ai_models.common import add_common_args, config_from_args, get_device, read_json, run_dir, seed_everything, set_threads, write_json
from ai_models.env.data import EnvData
from ai_models.env.mm_env import VecMMEnv
from ai_models.evaluate.metrics import episode_metrics, paired_bootstrap, rollout
from ai_models.models.experts import EXPERTS
from ai_models.models.policy_io import deterministic_action, load_actor

FILLS = ["snapshot_approx", "conservative"]


def pick_starts(data: EnvData, n: int, offset: int = 0) -> np.ndarray:
    k = np.linspace(0, len(data.starts) - 1, n + 1).astype(int)[:-1] + offset
    return data.starts[np.minimum(k, len(data.starts) - 1)]


def run_rule(name: str, params: dict, data: EnvData, cfg: dict, starts, fill: str, d_override=None, seed=0) -> tuple[dict, dict]:
    env_cfg = dict(cfg["env"])
    if d_override is not None:
        env_cfg["inv_threshold_frac"] = d_override
    env = VecMMEnv(data, env_cfg, cfg["data"]["tick_size"], len(starts), seed, True, False, fill_mode=fill, auto_reset=False)
    fn = EXPERTS[name]
    rec = rollout(env, lambda o: fn(env.raw(), params, env_cfg, cfg["data"]["tick_size"]), starts)
    return episode_metrics(rec, data, cfg["data"]["tick_size"], env_cfg["n_ref"]), rec


def tune_experts(cfg: dict, val: EnvData, out: Path) -> dict:
    g = cfg["evaluate"]["tune_grid"]
    starts = pick_starts(val, cfg["evaluate"]["episodes"])
    thr = cfg["policy"]["expert"]["signal_threshold"]
    best = {"ltiic": (-1e18, None), "liic": (-1e18, None)}
    for a, b, c, d in itertools.product(g["a"], g["b"], g["c"], g["d"]):
        p = {"a": a, "b": b, "c": c, "d": d, "signal_threshold": thr}
        m, _ = run_rule("ltiic", p, val, cfg, starts, "snapshot_approx", d)
        score = m["EPnL_mean"] if np.isfinite(m["EPnL_mean"]) else -1e18
        if score > best["ltiic"][0]:
            best["ltiic"] = (score, p)
        if c == 0.0 and score > best["liic"][0]:
            best["liic"] = (score, p)
    res = {"ltiic": best["ltiic"][1], "liic": best["liic"][1], "val_EPnL": {k: v[0] for k, v in best.items()},
           "selected_by": "mean episode P&L (the quantity the RL agent maximises) on VALIDATION episodes (snapshot_approx fills), then frozen"}
    write_json(out / "expert_params.json", res)
    return res


def md_table(rows: list[dict]) -> str:
    cols = ["EPnL_mean", "EPnL_bp_Nref", "MAP", "RPT", "PnLMAP", "Sharpe_daily", "max_drawdown", "fill_rate", "inventory_half_life_steps", "adverse_selection_ratio"]
    h = "| model | fills | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2) + "\n"
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    return h + "\n".join(f"| {r['model']} | {r['fill']} | " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--policies", nargs="*", default=[], help="label=policy_dir[:encoder_dir]")
    ap.add_argument("--skip-tune", action="store_true")
    ap.add_argument("--tune-only", action="store_true", help="tune the rule experts on VAL, write eval/expert_params.json and exit (run BEFORE policy training: LTIIC is the BC teacher)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out-tag", default="", help="write results to <run>/eval_<tag>/ instead of <run>/eval/ (used by `make fee-sweep`: --set env.fee_bp=X)")
    a = ap.parse_args()
    cfg = config_from_args(a)
    seed_everything(cfg["seed"]); set_threads(cfg)
    base = run_dir(cfg, "eval")
    out = run_dir(cfg, f"eval_{a.out_tag}") if a.out_tag else base
    val = EnvData(cfg, "val")
    ex_p = base / "expert_params.json"
    if a.skip_tune and ex_p.exists():
        experts = read_json(ex_p)
    else:
        experts = tune_experts(cfg, val, out)
        print("tuned LTIIC:", experts["ltiic"], "| LIIC:", experts["liic"])
    if a.tune_only:
        return
    data = EnvData(cfg, a.split)
    starts = pick_starts(data, cfg["evaluate"]["episodes"])
    rows, results, recs = [], {}, {}
    foic_p = {"d": cfg["policy"]["expert"]["d"]}
    for name, params in (("foic", foic_p), ("liic", experts["liic"]), ("ltiic", experts["ltiic"])):
        for fill in FILLS:
            m, rec = run_rule(name, params, data, cfg, starts, fill, params.get("d"))
            rows.append({"model": f"E0 {name.upper()}", "fill": fill, **m}); recs[(name, fill)] = m["epnl_per_episode"]
            results[f"E0_{name}_{fill}"] = m
    for spec in a.policies:
        label, _, rest = spec.partition("=")
        pdir, _, enc = rest.partition(":")
        enc = enc or "encoder"
        actor, ck = load_actor(run_dir(cfg, pdir, create=False) / "policy.pt")
        pd_ = EnvData(cfg, a.split, enc, news_placebo=bool(ck["meta"].get("news_placebo")))
        st = pick_starts(pd_, cfg["evaluate"]["episodes"])
        for fill in FILLS:
            env = VecMMEnv(pd_, cfg["env"], cfg["data"]["tick_size"], len(st), 0, ck["meta"]["use_signals"], ck["meta"]["use_news"], fill_mode=fill, auto_reset=False)
            rec = rollout(env, lambda o: deterministic_action(actor, ck["arch"]["algo"], o), st)
            m = episode_metrics(rec, pd_, cfg["data"]["tick_size"], cfg["env"]["n_ref"])
            if np.array_equal(st, starts):
                m["vs_LTIIC_paired_bootstrap"] = paired_bootstrap(np.array(m["epnl_per_episode"]), np.array(recs[("ltiic", fill)]))
            rows.append({"model": f"{label} ({ck['arch']['algo']}+BC)", "fill": fill, **m}); results[f"{label}_{fill}"] = m
    write_json(out / "results.json", results)
    syn = read_json(run_dir(cfg, "features", create=False) / "features.json")["synthetic"]
    md = [f"# Evaluation ({a.split} split) - run `{cfg['run_name']}`", ""]
    if syn:
        md += ["> **SYNTHETIC DATA. These numbers are a smoke test of the pipeline, not evidence of any trading skill.**", ""]
    md += ["Episodes per row: %d, steps per episode: %d, fills: snapshot_approx (optimistic) and conservative." % (cfg["evaluate"]["episodes"], cfg["env"]["episode_steps"]), "",
           md_table(rows), "", "Markout (bp per unit, + = good for the dealer) and attribution, snapshot_approx:", ""]
    for k, m in results.items():
        if k.endswith("snapshot_approx"):
            md.append(f"- {k}: markouts {json.dumps({x: round(y, 3) for x, y in m['markout_bp'].items()})}, attribution {json.dumps({x: round(y, 3) for x, y in m['attribution'].items()})}")
    (out / "report.md").write_text("\n".join(md))
    print(md_table(rows)); print("->", out / "report.md")


if __name__ == "__main__":
    main()
