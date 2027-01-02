"""Generate reproducible expanding BTCUSDT runs. Reserve the last block for a separate final run."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .quoteo_train import date_range, make_splits


def folds(dates, train=12, validation=3, test=5, embargo=1):
    if min(train, validation, test, embargo) < 1 or list(dates) != date_range(dates[0], dates[-1]):
        raise ValueError("expected consecutive days and positive split sizes")
    end = len(dates) - validation - test - 2 * embargo
    if end < train + test:
        raise ValueError("need at least one development fold and a final holdout")
    for n in reversed(range(end, train-1, -test)):
        split = make_splits(dates, n, validation, test, embargo)
        yield {"final": n == end, **split}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("--execute", choices=["development", "final"])
    ap.add_argument("--storage", required=True, type=Path)
    args = ap.parse_args()
    args.storage.mkdir(exist_ok=True, parents=True)
    plan = list(folds(date_range(args.start, args.end)))
    for fold in plan:
        last = fold["test"][-1]
        name = f"btc_{args.start}_{last}"
        cmd = [sys.executable, "-m", "ai_models.quoteo_train", "all", "--preset", "bybit_3day",
               "--start", args.start, "--end", last, "--storage", str(args.storage),
               "--set", f"run_name={name}", "--set", f"splits.train_days={len(fold['train'])}",
               "--set", "news.enabled=false", "--set", "policy.use_news=false",
               "--set", "env.fill_mode=queue_aware", "--ladder", "SAC,E1,E3,E3b,E4",
               "--ladder-multiseed", "SAC,E1,E3,E3b,E4", "--ladder-seeds", "0,1,2"]
        fold["command"] = cmd
    path = args.storage / "walk_forward.json"
    path.write_text(json.dumps(plan, indent=2))
    print(path)
    for fold in plan:
        if args.execute and fold["final"] == (args.execute == "final"):
            subprocess.run(fold["command"], check=True)


if __name__ == "__main__":
    main()
