"""Out-of-sample honesty report for the LightGBM signal heads (works on real and synthetic runs).

    python -m ai_models.evaluate.signal_report --config bybit_sanity.yaml
For val and test (and each test day) and each horizon it prints / writes <run>/eval/signal_report.json:
  * 3-class accuracy of the model vs (a) the majority class of the TRAIN set, (b) the majority class of the evaluation rows themselves (an ORACLE baseline)
  * log-loss vs the train prior and vs the evaluation-set prior (oracle)
  * directional skill on rows whose label is up or down: AUC of (p_up - p_down) and accuracy of its sign, with a block-bootstrap 95% CI (10-minute blocks)
Class thresholds are fixed from TRAIN, so a volatility regime change between train and test moves the class shares; the oracle baselines show that effect.
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from ai_models.common import HORIZON_NAMES, HORIZONS, N_CLASSES, add_common_args, config_from_args, read_json, run_dir, write_json


def _auc(score, up):
    return float(roc_auc_score(up, score)) if 0 < up.sum() < len(up) else float("nan")


def block_ci(score, up, blocks, n=300, seed=0):
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    idx = {b: np.flatnonzero(blocks == b) for b in ub}
    out = []
    for _ in range(n):
        pick = rng.choice(ub, len(ub))
        ii = np.concatenate([idx[b] for b in pick])
        out.append(_auc(score[ii], up[ii]))
    return [float(np.nanquantile(out, 0.025)), float(np.nanquantile(out, 0.975))]


def evaluate_block(p, y, prior_tr, blocks):
    lab = list(range(N_CLASSES))
    ev_prior = np.bincount(y, minlength=N_CLASSES) / len(y)
    r = {"n": int(len(y)), "class_share": ev_prior.round(3).tolist(), "acc": float((p.argmax(1) == y).mean()),
         "acc_majority_train": float((y == prior_tr.argmax()).mean()), "acc_majority_eval_ORACLE": float(ev_prior.max()),
         "logloss": float(log_loss(y, p, labels=lab)), "logloss_train_prior": float(log_loss(y, np.tile(prior_tr, (len(y), 1)), labels=lab)),
         "logloss_eval_prior_ORACLE": float(log_loss(y, np.tile(ev_prior, (len(y), 1)), labels=lab))}
    m = y != 1
    if m.sum() > 50:
        s = p[m, 2] - p[m, 0]
        up = (y[m] == 2).astype(int)
        r["dir_n"], r["dir_auc"] = int(m.sum()), _auc(s, up)
        r["dir_acc"] = float(((s > 0) == (up == 1)).mean())
        r["dir_auc_ci95_block_bootstrap"] = block_ci(s, up, blocks[m])
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    cfg = config_from_args(ap.parse_args())
    fdir, sdir = run_dir(cfg, "features", create=False), run_dir(cfg, "signals", create=False)
    prior = np.asarray(read_json(sdir / "prior.json"))
    rep = {}
    for split in ("val", "test"):
        m = np.load(fdir / split / "meta.npz")
        y = np.load(fdir / split / "labels.npy")
        sig = np.load(sdir / f"signals_{split}.npy")
        day = m["day_idx"]
        for j, H in enumerate(HORIZONS):
            ok = m["valid"] & (y[:, j] >= 0)
            blocks = np.arange(len(y)) // 1200
            rep[f"{split}/{HORIZON_NAMES[j]}"] = evaluate_block(sig[ok, 3 * j:3 * j + 3].astype(np.float64), y[ok, j].astype(int), prior[j], blocks[ok])
            for d in np.unique(day[ok]):
                k = ok & (day == d)
                if k.sum() > 2000:
                    rep[f"{split}/{HORIZON_NAMES[j]}/day{int(d)}"] = evaluate_block(sig[k, 3 * j:3 * j + 3].astype(np.float64), y[k, j].astype(int), prior[j], blocks[k])
    write_json(run_dir(cfg, "eval") / "signal_report.json", rep)
    print(f"{'block':22s} {'n':>7s} {'shares':>20s} {'acc':>6s} {'maj_tr':>6s} {'maj_ORA':>7s} {'LL':>6s} {'LL_tr':>6s} {'LL_ORA':>6s} {'dirAUC':>7s} {'CI95':>14s}")
    for k, r in rep.items():
        ci = r.get("dir_auc_ci95_block_bootstrap")
        print(f"{k:22s} {r['n']:7d} {str(r['class_share']):>20s} {r['acc']:6.3f} {r['acc_majority_train']:6.3f} {r['acc_majority_eval_ORACLE']:7.3f} "
              f"{r['logloss']:6.3f} {r['logloss_train_prior']:6.3f} {r['logloss_eval_prior_ORACLE']:6.3f} {r.get('dir_auc', float('nan')):7.3f} "
              f"{'' if ci is None else '[%.3f,%.3f]' % tuple(ci):>14s}")


if __name__ == "__main__":
    main()
