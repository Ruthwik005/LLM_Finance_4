"""Train the 4 LightGBM trend-signal heads with early stopping, vector-scaling (Platt-style) calibration and OUT-OF-FOLD signals for the RL agent.

    python -m ai_models.train.train_signals --config fast_smoke.yaml
Pipeline per horizon H in {20,120,240,600} steps:
  1. final model: fit on train rows (stride), early-stop on VAL-ES block;  2. calibrate on VAL-CAL block (distinct from ES);
  3. K-fold contiguous OOF on train with embargo >= 1 day (smoke: 1200 steps) -> leak-free training signals for the policy;
  4. val/test signals from the final model; report logloss/macro-F1 vs the train prior, ECE before/after, leakage alarms, gate.
"""
from __future__ import annotations

import argparse
import time

from ai_models.common import import_lightgbm
lgb = import_lightgbm()
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from ai_models.common import (HORIZON_NAMES, HORIZONS, N_CLASSES, add_common_args, config_from_args, run_dir, seed_everything,
                              set_threads, write_json, n_threads)
from ai_models.models.lightgbm_signals import apply_calibrator, ece_top_label, fit_vector_scaling, lgb_params


def load_split(fdir, name):
    sd = fdir / name
    m = np.load(sd / "meta.npz")
    return np.load(sd / "X_raw.npy", mmap_mode="r"), np.load(sd / "labels.npy"), m["valid"]


def metrics(p: np.ndarray, y: np.ndarray, prior: np.ndarray) -> dict:
    p = np.asarray(p, np.float64)
    p = p / p.sum(1, keepdims=True)
    pred = p.argmax(1)
    pp = np.tile(prior, (len(y), 1))
    lab = list(range(N_CLASSES))
    return {"n": int(len(y)), "logloss": float(log_loss(y, p, labels=lab)), "logloss_prior": float(log_loss(y, pp, labels=lab)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=lab)),
            "macro_f1_prior": float(f1_score(y, np.full(len(y), prior.argmax()), average="macro", labels=lab)),
            "balanced_acc": float(balanced_accuracy_score(y, pred)), "ece": ece_top_label(p, y),
            "mean_max_prob": float(p.max(1).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    cfg = config_from_args(ap.parse_args())
    sc = cfg["signals"]
    seed_everything(cfg["seed"]); set_threads(cfg)
    n_jobs = int(sc.get("n_jobs") or 0) or n_threads(cfg)
    fdir, sdir = run_dir(cfg, "features", create=False), run_dir(cfg, "signals")
    Xtr, ytr, vtr = load_split(fdir, "train")
    Xva, yva, vva = load_split(fdir, "val")
    Xte, yte, vte = load_split(fdir, "test")
    ntr, nva = len(Xtr), len(Xva)
    stride, emb, vemb = int(sc["train_stride"]), int(sc["embargo_steps"]), int(sc["val_embargo_steps"])
    # val thirds: ES | CAL | EVAL with embargo trimmed between blocks
    third = nva // 3
    blocks = {"es": (0, third - vemb), "cal": (third, 2 * third - vemb), "eval": (2 * third, nva)}
    params = lgb_params(sc, cfg["seed"], n_jobs)
    sig = {s: np.zeros((n, 12), np.float32) for s, n in (("train", ntr), ("val", nva), ("test", len(Xte)))}
    calib, report, prior_all = {}, {"horizons": {}}, []
    Xtr_all = np.asarray(Xtr)                      # train stride subset is small; OOF predicts per block below
    t0 = time.time()
    for j, H in enumerate(HORIZONS):
        yj = ytr[:, j]
        usable = vtr & (yj >= 0)
        prior = np.bincount(yj[usable], minlength=N_CLASSES) / max(1, usable.sum())
        prior_all.append(prior.tolist())
        idx_all = np.flatnonzero(usable)
        idx = idx_all[::stride]

        def sel(arr_valid, arr_y, lo, hi, step=1):
            r = np.arange(lo, hi)
            r = r[(arr_valid[lo:hi]) & (arr_y[lo:hi, j] >= 0)]
            return r[::step]
        es_i, cal_i = sel(vva, yva, *blocks["es"], 2), sel(vva, yva, *blocks["cal"])
        dtr = lgb.Dataset(Xtr_all[idx], yj[idx])
        des = lgb.Dataset(np.asarray(Xva[es_i]), yva[es_i, j], reference=dtr)
        mdl = lgb.train(params, dtr, num_boost_round=sc["n_estimators"], valid_sets=[des],
                        callbacks=[lgb.early_stopping(sc["early_stopping_rounds"], verbose=False)])
        best = max(10, mdl.best_iteration or sc["n_estimators"])
        mdl.save_model(str(sdir / f"lgbm_H{H}.txt"), num_iteration=best)
        # calibration on a block distinct from early stopping
        p_cal_raw = mdl.predict(np.asarray(Xva[cal_i]), num_iteration=best)
        cal = fit_vector_scaling(p_cal_raw, yva[cal_i, j])
        calib[str(H)] = cal
        # signals: val/test from the final model, calibrated
        def predict_all(X, valid, chunk=400_000):
            out = np.tile(prior.astype(np.float32), (len(X), 1))
            ii = np.flatnonzero(valid)
            for s in range(0, len(ii), chunk):
                k = ii[s:s + chunk]
                out[k] = apply_calibrator(cal, mdl.predict(np.asarray(X[k]), num_iteration=best))
            return out
        sig["val"][:, 3 * j:3 * j + 3] = predict_all(Xva, vva)
        sig["test"][:, 3 * j:3 * j + 3] = predict_all(Xte, vte)
        # out-of-fold on train: K contiguous blocks, purge+embargo around each block
        K = int(sc["oof_folds"]); edges = np.linspace(0, ntr, K + 1).astype(int)
        oof = np.tile(prior.astype(np.float32), (ntr, 1))
        oparams = dict(params)
        for k in range(K):
            a, b = edges[k], edges[k + 1]
            tr_i = idx[(idx < a - emb) | (idx >= b + emb)]
            if len(tr_i) < 1000:
                continue
            m_k = lgb.train(oparams, lgb.Dataset(Xtr_all[tr_i], yj[tr_i]), num_boost_round=best)
            ii = np.arange(a, b)[vtr[a:b]]
            for s in range(0, len(ii), 400_000):
                kk = ii[s:s + 400_000]
                oof[kk] = apply_calibrator(cal, m_k.predict(Xtr_all[kk]))
        sig["train"][:, 3 * j:3 * j + 3] = oof
        # report
        ev_i = sel(vva, yva, *blocks["eval"])
        pe = sig["val"][ev_i, 3 * j:3 * j + 3].astype(np.float64)
        raw_e = mdl.predict(np.asarray(Xva[ev_i]), num_iteration=best)
        sub = np.array_split(np.arange(len(ev_i)), 3)
        blk = [metrics(pe[s], yva[ev_i][s, j], prior) for s in sub]
        wins = sum(1 for m in blk if m["macro_f1"] - m["macro_f1_prior"] >= 0.01 and m["logloss_prior"] - m["logloss"] >= 0.01)
        full = metrics(pe, yva[ev_i, j], prior)
        full["ece_uncalibrated"] = ece_top_label(raw_e, yva[ev_i, j])
        te_i = np.flatnonzero(vte & (yte[:, j] >= 0))
        tm = metrics(sig["test"][te_i, 3 * j:3 * j + 3].astype(np.float64), yte[te_i, j], prior)
        oo = idx_all
        conf_gap = float(oof[oo].max(1).mean() - pe.max(1).mean())
        alarm = (full["balanced_acc"] > (0.55 if H <= 20 else 0.65 if H >= 600 else 1.0)) or \
                ((full["logloss_prior"] - full["logloss"]) / full["logloss_prior"] > 0.15)
        report["horizons"][HORIZON_NAMES[j]] = {"H_steps": H, "best_iteration": int(best), "prior": prior.tolist(), "val_eval": full,
                                                "val_eval_blocks": blk, "gate_blocks_passed": int(wins), "gate_pass": bool(wins >= 2),
                                                "test": tm, "oof_minus_val_confidence": conf_gap,
                                                "confidence_gap_ok": bool(conf_gap <= 0.03), "leakage_alarm": bool(alarm)}
        print(f"H={H:4d} ({HORIZON_NAMES[j]}): best_iter={best:4d} val logloss {full['logloss']:.4f} vs prior {full['logloss_prior']:.4f} | "
              f"macroF1 {full['macro_f1']:.3f} vs {full['macro_f1_prior']:.3f} | ECE {full['ece_uncalibrated']:.3f}->{full['ece']:.3f} | "
              f"OOF-val conf gap {conf_gap:+.3f} | gate {wins}/3 {'ALARM' if alarm else ''}")
    write_json(sdir / "calib.json", calib)
    write_json(sdir / "prior.json", prior_all)
    report["gate_overall"] = bool(all(h["gate_pass"] for h in report["horizons"].values()))
    report["note"] = "gate/ECE computed on the VAL-EVAL block; test numbers touched once for reporting only"
    report["seconds"] = time.time() - t0
    write_json(sdir / "signals_report.json", report)
    for s, a in sig.items():
        np.save(sdir / f"signals_{s}.npy", a)
    print(f"signals -> {sdir} ({report['seconds']:.1f}s)")


if __name__ == "__main__":
    main()
