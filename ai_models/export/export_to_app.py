"""Export a trained run to `artifacts/models/<name>/` so the app's Model Centre lists it and `load_quoter` can serve it.

    python -m ai_models.export.export_to_app --config fast_smoke.yaml --policy policy_finetune --name quoteo-smoke-v0 --kind smoke
    python -m ai_models.export.export_to_app --config btc_bybit_default.yaml --policy policy_E5 --encoder enc_E5 --name quoteo-btc-sac-v1 --kind research
    python -m ai_models.export.export_to_app --config fast_smoke.yaml --rule-only --name quoteo-smoke-ltiic    # tuned LTIIC on LightGBM signals, no NN
Directory written: model_card.json, serving_config.json, lgbm_H*.txt, calib.json, encoder.pt, policy.pt, expert.json.
`--zip` also writes <name>.zip next to it (for sharing / publishing, see pretrained/README.md).
Metrics in the card are copied from the run's reports and ONLY if they exist; nothing is invented. Smoke models are labelled.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import zipfile
from pathlib import Path

from ai_models.common import REPO_ROOT, FEATURE_NAMES, HORIZON_NAMES, add_common_args, config_from_args, read_json, run_dir, stable_hash, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--name", required=True)
    ap.add_argument("--policy", default="policy", help="policy directory name under the run dir")
    ap.add_argument("--encoder", default="encoder")
    ap.add_argument("--kind", default="research", choices=["smoke", "research", "pretrained"])
    ap.add_argument("--rule-only", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "artifacts" / "models"))
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--skip-selfcheck", action="store_true")
    a = ap.parse_args()
    cfg = config_from_args(a)
    rd = run_dir(cfg, create=False)
    out = Path(a.out) / a.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    feats = read_json(rd / "features" / "features.json")
    scaler = read_json(rd / "features" / "scaler.json")
    assert scaler["feature_names"] == list(FEATURE_NAMES), "scaler feature_names != FEATURE_NAMES: rebuild features"
    assert len(scaler["mean"]) == len(scaler["std"]) == len(FEATURE_NAMES), "scaler length != F"
    files = []

    def cp(src: Path, dst: str):
        shutil.copy2(src, out / dst); files.append(dst)

    for h in (20, 120, 240, 600):
        cp(rd / "signals" / f"lgbm_H{h}.txt", f"lgbm_H{h}.txt")
    cp(rd / "signals" / "calib.json", "calib.json")
    expert_p = rd / "eval" / "expert_params.json"
    if expert_p.exists():
        cp(expert_p, "expert.json")
    pc, use_sig, use_news, algo, pol_meta = cfg["policy"], cfg["policy"]["use_signals"], cfg["policy"]["use_news"], None, {}
    if not a.rule_only:
        cp(rd / a.encoder / "encoder.pt", "encoder.pt")
        cp(rd / a.policy / "policy.pt", "policy.pt")
        pol_meta = read_json(rd / a.policy / "policy_meta.json")
        use_sig, use_news, algo = pol_meta["use_signals"], pol_meta["use_news"], pol_meta["algo"]
    elif not expert_p.exists():
        raise SystemExit("--rule-only needs eval/expert_params.json (run ai_models.evaluate.run_ladder first)")
    news_meta = run_dir(cfg, "news", create=False) / "news_meta.json"
    serving_cfg = {"feature_names": FEATURE_NAMES, "feature_schema_hash": stable_hash(list(FEATURE_NAMES)), "scaler": {k: scaler[k] for k in ("mean", "std", "clip")}, "encoder": cfg["encoder"],
                   "env": pol_meta.get("env", cfg["env"]), "tick_size": cfg["data"]["tick_size"], "use_signals": use_sig, "use_news": use_news,
                   "news_scaler": read_json(news_meta)["scaler"] if (use_news and news_meta.exists()) else None, "algo": algo,
                   "horizons": HORIZON_NAMES, "instrument": cfg["data"]["instrument"]}
    write_json(out / "serving_config.json", serving_cfg); files.append("serving_config.json")
    metrics: dict = {}
    sr = rd / "signals" / "signals_report.json"
    if sr.exists():
        rep = read_json(sr)
        metrics["signals_val_macro_f1"] = {k: round(v["val_eval"]["macro_f1"], 4) for k, v in rep["horizons"].items()}
        metrics["signals_val_logloss_vs_prior"] = {k: [round(v["val_eval"]["logloss"], 4), round(v["val_eval"]["logloss_prior"], 4)] for k, v in rep["horizons"].items()}
        metrics["signals_gate_pass"] = rep["gate_overall"]
    if not a.rule_only:
        er = rd / a.encoder / "encoder_report.json"
        if er.exists():
            e = read_json(er)
            metrics["encoder"] = {"kind": e["kind"], "val_macro_f1_1m": round(e["val_macro_f1_120"], 4), "linear_probe_macro_f1_1m": round(e["linear_probe_macro_f1_120"], 4), "stop_rule_pass": e["stop_rule_pass"]}
        metrics["policy_best_val_return_bp"] = pol_meta.get("best_val_return")
    res = rd / "eval" / "results.json"
    if res.exists():
        r = read_json(res)
        metrics["eval_test"] = {k: {"EPnL_mean": round(v["EPnL_mean"], 3), "PnLMAP": round(v["PnLMAP"], 3), "max_drawdown": round(v["max_drawdown"], 3)}
                                for k, v in r.items() if k.endswith("snapshot_approx") or k.endswith("conservative")}
    gate = rd / "eval" / "dealer_gate.json"
    if gate.exists() and not a.rule_only:
        metrics["dealer_gate"] = read_json(gate)
    synthetic = bool(feats["synthetic"])
    kind = "smoke" if (synthetic and a.kind != "smoke") else a.kind
    version = f"{kind}-{stable_hash([a.name, metrics, files])[:8]}"
    nc = cfg["news"]
    news_on = bool(nc["enabled"]) and bool(use_news)
    news_info = {"enabled": news_on, "scope": (nc.get("scope", "market_wide") if news_on else "none"),
                 "source": (("synthetic" if synthetic else nc.get("source", "")) if news_on else ""),
                 "backend": (nc["backend"] if news_on else "none")}
    card = {"name": a.name, "kind": "rule-signals" if a.rule_only else "policy", "version": version,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "data": {"symbol": feats["symbol"], "synthetic": synthetic, "train_days": feats["splits"]["train"], "val_days": feats["splits"]["val"],
                     "test_days": feats["splits"]["test"], "feature_hash": feats["feature_hash"], "scaler_hash": feats["scaler_hash"],
                     "news_matched": bool(cfg["news"]["matched"]) and use_news},
            "news": news_info,
            "metrics": metrics, "feature_names": FEATURE_NAMES, "files": files, "tags": ["smoke", "synthetic"] if synthetic else [],
            "algo": algo, "encoder_kind": cfg["encoder"]["kind"] if not a.rule_only else None, "mode": pol_meta.get("mode"),
            "disclaimer": ("SMOKE MODEL trained on SYNTHETIC data to exercise the pipeline. It has no market value and must not be used as evidence."
                           if synthetic else "Research model. Simulation only. Past replay performance does not predict anything live.")}
    write_json(out / "model_card.json", card)
    print("exported ->", out)
    if not a.skip_selfcheck:
        from ai_models.serving.selfcheck import check
        sc = check(str(out), cfg, 300)
        print("self-check:", sc)
        card["metrics"]["serving"] = {k: sc[k] for k in ("latency_ms_p50", "latency_ms_p95", "latency_ms_max", "fallback_rate", "out_of_bounds", "deterministic")}
        write_json(out / "model_card.json", card)
    if a.zip:
        zp = Path(a.out) / f"{a.name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in out.iterdir():
                z.write(f, f"{a.name}/{f.name}")
        print("zip ->", zp)


if __name__ == "__main__":
    main()
