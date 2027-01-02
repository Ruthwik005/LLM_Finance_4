"""Train the market encoder (TCN / TCN+feature-axis MHA / Transformer) with 4 auxiliary horizon heads, then precompute embeddings.

    python -m ai_models.train.train_encoder --config fast_smoke.yaml
    python -m ai_models.train.train_encoder --config encoder_tcn.yaml --out-name enc_tcn          # ladder variant E1
    python -m ai_models.train.train_encoder --init-from path/to/encoder.pt --lr-scale 0.3          # FINE-TUNE an existing encoder
Leakage guard: the encoder trains only on the first `train_frac_of_train` (60%) of train rows; the policy later trains on the last
40% (+embargo), so the policy never sees embeddings produced by a network that was fit on the same rows.
Stop rule: a linear probe on the same F features is compared by val macro-F1 at H=120 steps (embedding must win by >= 0.01).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch import nn

from ai_models.common import (check_scaler, F, HORIZONS, add_common_args, config_from_args, feature_hash, get_device, read_json, run_dir,
                              seed_everything, set_threads, stable_hash, write_json)
from ai_models.models.encoder import build_encoder


class Windows:
    """Vectorised window gather from a (memory-mapped) scaled feature matrix."""

    def __init__(self, X, seg, valid, y, L):
        self.X, self.L, self.off = X, L, np.arange(-L + 1, 1)
        n = len(X)
        t = np.arange(n)
        ok = valid & (t >= L - 1)
        ok[L - 1:] &= seg[L - 1:] == seg[: n - L + 1]
        self.y = y
        self.ends = np.flatnonzero(ok)

    def batch(self, ends):
        return torch.from_numpy(np.ascontiguousarray(self.X[ends[:, None] + self.off]))


def load(fdir, name):
    m = np.load(fdir / name / "meta.npz")
    return np.load(fdir / name / "X.npy", mmap_mode="r"), m["seg"], m["valid"], np.load(fdir / name / "labels.npy")


@torch.no_grad()
def evaluate(model, w: Windows, ends, device, bs=2048):
    model.eval()
    ls, n, preds, ys = 0.0, 0, [], []
    ce = nn.CrossEntropyLoss(ignore_index=-1, reduction="sum")
    for i in range(0, len(ends), bs):
        e = ends[i:i + bs]
        _, lg = model(w.batch(e).to(device))
        y = torch.from_numpy(w.y[e].astype(np.int64)).to(device)
        ls += sum(ce(lg[:, j], y[:, j]).item() for j in range(len(HORIZONS)))
        n += int((y >= 0).sum().item())
        preds.append(lg[:, 1].argmax(-1).cpu().numpy()); ys.append(y[:, 1].cpu().numpy())
    p, yy = np.concatenate(preds), np.concatenate(ys)
    m = yy >= 0
    return ls / max(1, n), float(f1_score(yy[m], p[m], average="macro", labels=[0, 1, 2]))


@torch.no_grad()
def compute_embeddings(model, w: Windows, device, out_path, embed_dim, bs=4096):
    model.eval()
    E = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(len(w.X), embed_dim))
    E[:] = 0
    for i in range(0, len(w.ends), bs):
        e = w.ends[i:i + bs]
        emb, _ = model(w.batch(e).to(device))
        E[e] = emb.cpu().numpy().astype(np.float16)
    E.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--out-name", default="encoder", help="subdirectory under the run dir")
    ap.add_argument("--init-from", default=None, help="encoder.pt to continue training (fine-tune)")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--no-embeddings", action="store_true")
    a = ap.parse_args()
    cfg = config_from_args(a)
    ec = cfg["encoder"]
    seed_everything(cfg["seed"]); set_threads(cfg)
    device = get_device(cfg)
    fdir, odir = run_dir(cfg, "features", create=False), run_dir(cfg, a.out_name)
    check_scaler(fdir)
    L = ec["seq_len"]
    Xtr, str_, vtr, ytr = load(fdir, "train")
    Xva, sva, vva, yva = load(fdir, "val")
    cut = int(len(Xtr) * ec["train_frac_of_train"])
    wtr = Windows(Xtr, str_, vtr & (np.arange(len(Xtr)) < cut), ytr, L)
    wva = Windows(Xva, sva, vva, yva, L)
    tr_ends_all = wtr.ends[(ytr[wtr.ends] >= 0).any(1)]
    va_ends = wva.ends[(yva[wva.ends] >= 0).any(1)]
    va_ends = va_ends[:: max(1, len(va_ends) // ec["max_val_windows"])]
    model = build_encoder(ec).to(device)
    if a.init_from:
        ck = torch.load(a.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        print(f"fine-tuning from {a.init_from}")
    opt = torch.optim.AdamW(model.parameters(), lr=ec["lr"] * a.lr_scale, weight_decay=ec["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ec["epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    rng = np.random.default_rng(cfg["seed"])
    best, bad, hist, t0 = 1e9, 0, [], time.time()
    stride = max(1, int(ec["train_stride"]))
    for ep in range(ec["epochs"]):
        model.train()
        ends = tr_ends_all[rng.integers(0, stride)::stride]
        rng.shuffle(ends)
        ends = ends[: ec["max_train_windows"]]
        tl, nb = 0.0, 0
        for i in range(0, len(ends) - ec["batch_size"] + 1, ec["batch_size"]):
            e = ends[i:i + ec["batch_size"]]
            x = wtr.batch(e).to(device)
            y = torch.from_numpy(ytr[e].astype(np.int64)).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                _, lg = model(x)
                loss = sum(ce(lg[:, j], y[:, j]) for j in range(len(HORIZONS))) / len(HORIZONS)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), ec["grad_clip"])
            scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        sched.step()
        vl, f1 = evaluate(model, wva, va_ends, device)
        hist.append({"epoch": ep + 1, "train_loss": tl / max(1, nb), "val_loss": vl, "val_macro_f1_120": f1, "seconds": time.time() - t0})
        print(f"epoch {ep + 1}/{ec['epochs']} train {tl / max(1, nb):.4f} val {vl:.4f} macroF1@1m {f1:.3f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            torch.save({"state": model.state_dict(), "encoder_cfg": ec, "n_features": F, "feature_hash": feature_hash(),
                        "scaler_hash": read_json(fdir / "scaler.json")["hash"], "config_hash": stable_hash(ec),
                        "train_rows_used": int(cut), "epoch": ep + 1}, odir / "encoder.pt")
        else:
            bad += 1
            if bad >= ec["patience"]:
                print("early stop"); break
    ck = torch.load(odir / "encoder.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state"])
    # linear probe on the SAME F features (stop rule)
    sub = tr_ends_all[:: max(1, len(tr_ends_all) // 30000)]
    ok = ytr[sub, 1] >= 0
    probe = LogisticRegression(max_iter=300).fit(np.asarray(Xtr[sub[ok]]), ytr[sub[ok], 1])
    ve = va_ends[yva[va_ends, 1] >= 0]
    probe_f1 = float(f1_score(yva[ve, 1], probe.predict(np.asarray(Xva[ve])), average="macro", labels=[0, 1, 2]))
    vl, f1 = evaluate(model, wva, va_ends, device)
    rep = {"kind": ec["kind"], "val_loss": vl, "val_macro_f1_120": f1, "linear_probe_macro_f1_120": probe_f1,
           "stop_rule_pass": bool(f1 - probe_f1 >= 0.01), "history": hist,
           "rl_train_start_row": int(cut + ec["embargo_steps"]), "params": int(sum(p.numel() for p in model.parameters()))}
    print(f"encoder[{ec['kind']}] val macroF1@1m {f1:.3f} vs linear probe {probe_f1:.3f} -> stop-rule {'PASS' if rep['stop_rule_pass'] else 'NO GAIN (report as such)'}")
    write_json(odir / "encoder_report.json", rep)
    if not a.no_embeddings:
        for name in ("train", "val", "test"):
            X, seg, valid, y = load(fdir, name)
            w = Windows(X, seg, valid, y, L)
            compute_embeddings(model, w, device, odir / f"embeddings_{name}.npy", ec["embed_dim"])
        print("embeddings ->", odir, f"({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
