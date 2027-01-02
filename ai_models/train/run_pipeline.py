"""End-to-end orchestrator: data -> features -> audit -> signals -> news -> encoder -> policy -> evaluate -> gate -> export.

    python -m ai_models.train.run_pipeline --config fast_smoke.yaml --name quoteo-smoke-v0          # minutes, SYNTHETIC data
    python -m ai_models.train.run_pipeline --config btc_bybit_default.yaml --skip data --name quoteo-btc-v1   # real data prepared before
    python -m ai_models.train.run_pipeline --config fast_smoke.yaml --ladder E1,E3,E4 --only ladder      # experiment ladder
Policy stage runs scratch -> finetune (from the scratch checkpoint) -> pretrained (loads the scratch checkpoint as if downloaded).
News is part of the main model (market-wide sentiment, FinBERT); the ladder also runs E2p (news scores shuffled = placebo).
Use --only/--skip with step names: data features audit signals news encoder policy evaluate gate export ladder
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time

import yaml

from ai_models.common import PKG_ROOT, REPO_ROOT, STORAGE, load_config, run_dir, storage_path

STEPS = ["data", "features", "audit", "signals", "news", "encoder", "policy", "evaluate", "gate", "export"]


def flatten(d: dict, prefix: str = "") -> list[str]:
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += flatten(v, f"{prefix}{k}.")
        else:
            out.append(f"{prefix}{k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--name", default=None, help="exported model name (artifacts/models/<name>)")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--ladder", default="", help="comma list of ladder ids, e.g. E1,E3,E4,E5")
    ap.add_argument("--ladder-seeds", default="0", help="comma list of seeds for ladder entries in --ladder-multiseed (others use the first seed only)")
    ap.add_argument("--ladder-multiseed", default="", help="ladder ids that run every seed in --ladder-seeds, e.g. E1,E4,E5")
    ap.add_argument("--final-policy", default="policy_finetune")
    ap.add_argument("--out-models", default=str(REPO_ROOT / "artifacts" / "models"))
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    base = ["--config", *a.config] + sum([["--set", o] for o in a.overrides], [])
    py = sys.executable
    name = a.name or f"quoteo-{cfg['run_name']}-v0"
    steps = [s for s in (a.only or STEPS) if s not in a.skip]
    if a.ladder and "ladder" not in steps and a.only is None:
        steps.append("ladder")

    def run(mod: str, *args: str) -> None:
        cmd = [py, "-m", mod, *base, *args]
        print(f"\n$ {' '.join(cmd[2:])}", flush=True)
        t = time.time()
        r = subprocess.run(cmd, cwd=REPO_ROOT)
        if r.returncode != 0:
            raise SystemExit(f"step failed ({mod}, exit {r.returncode})")
        print(f"  ({time.time() - t:.0f}s)", flush=True)

    t_all = time.time()
    d = cfg["data"]
    kind = "smoke" if d["synthetic"] else "research"
    if "data" in steps:
        if d["synthetic"]:
            g = d["synthetic_gen"]
            # the synthetic generator takes no --config (it has its own flags), so call it without the shared args
            cmd = [py, "-m", "ai_models.data.synthetic", "--out", str(storage_path(d["replay_dir"])), "--symbol", d["symbol"], "--start", d["start"],
                   "--end", d["end"], "--hours", str(g["hours_per_day"]), "--base-price", str(g["base_price"]), "--tick", str(d["tick_size"]),
                   "--seed", str(g["seed"])]
            print("\n$", " ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)
            if cfg["news"]["enabled"]:
                cmd = [py, "-m", "ai_models.data.download_news", "synthetic", "--start", d["start"], "--end", d["end"]]
                print("\n$", " ".join(cmd[2:]), flush=True)
                subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        else:
            print("real data: run download_bybit + convert_bybit first (see ai_models/README.md); checking presence only")
            if not any((storage_path(d["replay_dir"]) / d["symbol"]).glob("*.parquet")):
                raise SystemExit("no replay parquet found. python -m ai_models.data.download_bybit ... && python -m ai_models.data.convert_bybit ...")
            if cfg["news"]["enabled"] and not storage_path(cfg["news"]["path"]).exists():
                raise SystemExit(f"news.enabled=true but {storage_path(cfg['news']['path'])} is missing. Run (see DATASETS.md): download_news hf --subset "
                                 "yahoo_finance_felixdrinkall, prepare-hf, verify; or pass --set news.enabled=false --set policy.use_news=false")
    if "features" in steps:
        run("ai_models.features.build_features")
    if "audit" in steps:
        run("ai_models.data.audit")
    if "signals" in steps:
        run("ai_models.train.train_signals")
    if "news" in steps and cfg["news"]["enabled"]:
        run("ai_models.train.score_news")           # news path comes from config news.path (synthetic parquet in smoke configs)
    if "encoder" in steps:
        run("ai_models.train.train_encoder")
    if "policy" in steps:
        run("ai_models.evaluate.run_ladder", "--tune-only")      # LTIIC (behaviour-cloning teacher) is tuned on VAL before the policy is trained
        run("ai_models.train.train_policy", "--mode", "scratch", "--out-name", "policy_scratch")
        run("ai_models.train.train_policy", "--mode", "finetune", "--init-from", str(run_dir(cfg, "policy_scratch") / "policy.pt"),
            "--steps", str(max(500, cfg["policy"]["steps"] // 2)), "--lr-scale", "0.3", "--out-name", "policy_finetune")
        demo = run_dir(cfg, "pretrained_demo")
        shutil.copy2(run_dir(cfg, "policy_scratch") / "policy.pt", demo / "policy.pt")      # stands in for a downloaded checkpoint
        run("ai_models.train.train_policy", "--mode", "pretrained", "--init-from", str(demo), "--out-name", "policy_pretrained")
    if "evaluate" in steps:
        run("ai_models.evaluate.run_ladder", "--policies", "scratch=policy_scratch", "finetune=policy_finetune", "pretrained=policy_pretrained")
    if "gate" in steps:
        stage = run_dir(cfg, "staging")        # export to a staging dir so the gate can also measure the serving fallback rate
        run("ai_models.export.export_to_app", "--name", "final", "--policy", a.final_policy, "--kind", kind, "--out", str(stage), "--skip-selfcheck")
        run("ai_models.evaluate.dealer_gate", "--policy", a.final_policy, "--model-dir", str(stage / "final"))
    if "export" in steps:
        run("ai_models.export.export_to_app", "--name", name, "--policy", a.final_policy, "--kind", kind, "--out", a.out_models)
        run("ai_models.export.export_to_app", "--name", name + "-rule", "--rule-only", "--kind", kind, "--out", a.out_models)
    if "ladder" in steps and a.ladder:
        lad = yaml.safe_load((PKG_ROOT / "configs" / "ladder.yaml").read_text())
        pols = []
        for eid in a.ladder.split(","):
            e = lad[eid]
            ov_args = sum([["--set", o] for o in flatten({k: v for k, v in e.items() if k != "desc"})], [])
            enc = f"enc_{e['encoder']['kind']}"
            if not (run_dir(cfg, enc, create=False) / "encoder.pt").exists():
                run("ai_models.train.train_encoder", "--out-name", enc, *ov_args)
            seeds = [int(x) for x in a.ladder_seeds.split(",")]
            for sd in (seeds if eid in a.ladder_multiseed.split(",") else seeds[:1]):
                tag = eid if sd == seeds[0] else f"{eid}_s{sd}"
                run("ai_models.train.train_policy", "--mode", "scratch", "--enc-name", enc, "--out-name", f"policy_{tag}", *ov_args, "--set", f"seed={sd}")
                pols.append(f"{tag}=policy_{tag}:{enc}")
        run("ai_models.evaluate.run_ladder", "--skip-tune", "--policies", *pols)
    print(f"\npipeline finished in {time.time() - t_all:.0f}s. Models: {a.out_models}/{name}")


if __name__ == "__main__":
    main()
