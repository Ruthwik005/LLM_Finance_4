"""Train / fine-tune / load a market-making policy (SAC+BC or TD3+BC) on precomputed encoder embeddings + LightGBM signals.

THREE MODES
  scratch     python -m ai_models.train.train_policy --config fast_smoke.yaml --mode scratch --out-name policy_scratch
  finetune    python -m ai_models.train.train_policy --config fast_smoke.yaml --mode finetune --init-from <run>/policy_scratch/policy.pt \
                  --steps 2000 --lr-scale 0.3 --out-name policy_finetune [--freeze-fusion]
  pretrained  python -m ai_models.train.train_policy --config fast_smoke.yaml --mode pretrained --init-from ai_models/pretrained/<name> \
                  --out-name policy_pretrained        (no training: load + validate + evaluate + re-save in this run)
Encoder note: embeddings are precomputed from a FROZEN encoder (--freeze-encoder, default). To fine-tune the encoder itself use
`train_encoder.py --init-from ...` and re-run this script (the replay buffer stores 89-d vectors, not raw windows).
Resume: --resume continues from <out>/ckpt_last.pt (networks + optimisers + step; the replay buffer is refilled, see README).
Logs: <out>/train_log.csv (no tensorboard). Best checkpoint by validation return -> <out>/policy.pt.
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch

from ai_models.common import (add_common_args, check_scaler, config_from_args, feature_hash, get_device, read_json, run_dir, seed_everything,
                              set_threads, stable_hash, write_json)
from ai_models.env.data import EnvData
from ai_models.env.mm_env import VecMMEnv
from ai_models.models.experts import ltiic_actions
from ai_models.models.rl_common import ReplayBuffer, quick_eval
from ai_models.models.sac_bc import SACBC
from ai_models.models.td3_bc import TD3BC


def expert_params(cfg: dict) -> dict:
    p = dict(cfg["policy"]["expert"])
    tuned = run_dir(cfg, "eval", create=False) / "expert_params.json"
    if tuned.exists():
        p.update(read_json(tuned)["ltiic"])
    return p


def make_agent(algo: str, embed_dim: int, pc: dict, device, sig_off: bool, news_off: bool, lr_scale: float = 1.0):
    cls = SACBC if algo == "sac" else TD3BC
    return cls(embed_dim, pc, device, sig_off, news_off, lr_scale)


def arch_signature(algo, embed_dim, pc, sig_off, news_off) -> dict:
    return {"algo": algo, "embed_dim": embed_dim, "hidden": list(pc["hidden"]), "sig_off": sig_off, "news_off": news_off}


def resolve_policy_file(p: str) -> Path:
    q = Path(p)
    if q.is_dir():
        q = q / "policy.pt"
    if not q.exists():
        raise FileNotFoundError(f"policy checkpoint not found: {p}")
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--mode", choices=["scratch", "finetune", "pretrained"], default="scratch")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--out-name", default="policy")
    ap.add_argument("--enc-name", default="encoder", help="encoder directory name under the run dir")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--algo", choices=["sac", "td3"], default=None)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true", default=True)
    ap.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false")
    ap.add_argument("--freeze-fusion", action="store_true", help="finetune only the heads (freeze the 256-128 fusion trunk)")
    ap.add_argument("--bc-lambda0", type=float, default=None, help="override BC weight (finetune default: 0.5 * config value)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fill-mode", default=None)
    a = ap.parse_args()
    cfg = config_from_args(a)
    check_scaler(run_dir(cfg, "features", create=False))
    pc = cfg["policy"]
    if a.algo:
        pc["algo"] = a.algo
    if a.steps:
        pc["steps"] = a.steps
    if not a.freeze_encoder:
        raise SystemExit("--no-freeze-encoder: embeddings are precomputed; fine-tune the encoder with train_encoder.py --init-from, then re-run this script.")
    seed_everything(cfg["seed"]); set_threads(cfg)
    pdev = str(pc.get("device", "inherit"))        # policy.device: inherit (= top-level device) | auto | cpu | cuda
    device = get_device(cfg if pdev == "inherit" else {"device": pdev})
    print(f"policy device: {device}", flush=True)
    out = run_dir(cfg, a.out_name)
    tick = cfg["data"]["tick_size"]
    enc_rep = read_json(run_dir(cfg, a.enc_name, create=False) / "encoder_report.json")
    train_d = EnvData(cfg, "train", a.enc_name, rl_start_row=enc_rep["rl_train_start_row"] if cfg["encoder"]["train_frac_of_train"] < 1 else 0,
                     news_placebo=bool(pc.get("news_placebo")))
    val_d = EnvData(cfg, "val", a.enc_name, news_placebo=bool(pc.get("news_placebo")))
    sig_off, news_off = not pc["use_signals"], not pc["use_news"]
    n_envs = pc["n_envs"]
    env_cfg = dict(cfg["env"])
    if a.fill_mode:
        env_cfg["fill_mode"] = a.fill_mode
    env = VecMMEnv(train_d, env_cfg, tick, n_envs, cfg["seed"], pc["use_signals"], pc["use_news"])
    eval_env = VecMMEnv(val_d, env_cfg, tick, pc["eval_episodes"], cfg["seed"] + 1, pc["use_signals"], pc["use_news"], auto_reset=False)
    eval_starts = val_d.starts[np.linspace(0, len(val_d.starts) - 1, pc["eval_episodes"]).astype(int)]
    E, D = train_d.embed_dim, env.obs_dim
    algo = pc["algo"]
    lr_scale = a.lr_scale
    agent = make_agent(algo, E, pc, device, sig_off, news_off, lr_scale)
    sig_now = arch_signature(algo, E, pc, sig_off, news_off)
    start_step = 0

    rscale = {"v": None}                                 # reward scale: rewards are multiplied by this in the buffers only (env/eval stay in bp)

    def load_into(agent, path: Path, optimizers: bool):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck["arch"] != sig_now:
            raise SystemExit(f"architecture mismatch loading {path}:\n  checkpoint {ck['arch']}\n  current    {sig_now}\n"
                             "Use matching --algo / policy.use_signals / policy.use_news / encoder.embed_dim, or train from scratch.")
        agent.load(ck["agent"], optimizers=optimizers)
        if ck.get("meta", {}).get("reward_scale"):
            rscale["v"] = float(ck["meta"]["reward_scale"])    # critics were trained at this scale: keep it when continuing
        return ck

    meta = {"mode": a.mode, "init_from": a.init_from, "algo": algo, "arch": sig_now, "feature_hash": feature_hash(),
            "encoder_kind": cfg["encoder"]["kind"], "fill_mode": env_cfg["fill_mode"], "env": env_cfg, "obs_dim": D,
            "use_signals": pc["use_signals"], "use_news": pc["use_news"], "news_placebo": bool(pc.get("news_placebo")), "seed": cfg["seed"], "config_hash": stable_hash(pc),
            "synthetic_data": read_json(run_dir(cfg, "features", create=False) / "features.json")["synthetic"]}

    if a.mode == "pretrained":
        if not a.init_from:
            raise SystemExit("--mode pretrained needs --init-from <dir or policy.pt>")
        ck = load_into(agent, resolve_policy_file(a.init_from), optimizers=False)
        res = quick_eval(eval_env, lambda o: agent.act(o, deterministic=True), eval_starts)
        torch.save({"agent": agent.state(), "arch": sig_now, "meta": {**ck.get("meta", {}), **meta, "pretrained_from": str(a.init_from)}}, out / "policy.pt")
        write_json(out / "policy_meta.json", {**meta, "val_eval": res})
        print(f"[pretrained] loaded {a.init_from}; val episode return {res['return_mean']:.3f} bp (+-{res['return_std']:.3f}) -> {out / 'policy.pt'}")
        return

    ex_params = expert_params(cfg)
    ex_cfg = dict(env_cfg)
    ex_cfg["inv_threshold_frac"] = ex_params["d"] if "d" in ex_params else env_cfg["inv_threshold_frac"]

    def expert_act(e: VecMMEnv) -> np.ndarray:
        return ltiic_actions(e.raw(), ex_params, env_cfg, tick)

    lam0 = pc["bc"]["lambda0"] if a.bc_lambda0 is None else a.bc_lambda0
    if a.mode == "finetune":
        if not a.init_from:
            raise SystemExit("--mode finetune needs --init-from <dir or policy.pt>")
        load_into(agent, resolve_policy_file(a.init_from), optimizers=False)
        if a.bc_lambda0 is None:
            lam0 = 0.5 * lam0                       # gentle anchor to the expert while adapting to new data
        pc["learning_starts"] = min(pc["learning_starts"], 1000)
        if a.freeze_fusion:
            agent.freeze_fusion()
        print(f"[finetune] from {a.init_from}, lr x{lr_scale}, bc lambda0={lam0}, freeze_fusion={a.freeze_fusion}")

    log_p, ck_p = out / "train_log.csv", out / "ckpt_last.pt"
    if a.resume and ck_p.exists():
        ck = load_into(agent, ck_p, optimizers=True)
        start_step = ck["step"]
        print(f"[resume] from step {start_step}")
    buf, ebuf = ReplayBuffer(pc["buffer_size"], D), ReplayBuffer(max(pc["bc"]["expert_steps"], 1), D)
    rng = np.random.default_rng(cfg["seed"] + start_step)
    total = pc["steps"]
    decay_steps = max(1, int(pc["bc"]["decay_frac"] * total))
    lam_floor = float(pc["bc"].get("floor_frac", 0.0)) * lam0          # BC never fully fades when floor_frac > 0 (anchors the actor to the rule teacher)
    t0 = time.time()

    # ---- expert rollouts: initial exploration data + 10% expert batch share (a_E stored with every transition)
    obs = env.reset()
    n_exp = 0 if lam0 <= 0 and pc["bc"]["expert_buffer_frac"] <= 0 else pc["bc"]["expert_steps"]
    while n_exp > 0 and ebuf.n < n_exp:
        ae = expert_act(env)
        a_run = np.clip(ae + 0.1 * rng.standard_normal(ae.shape), -1, 1).astype(np.float32)
        nobs, r, done, _ = env.step(a_run)
        ebuf.add(obs, a_run, r, nobs, np.zeros(n_envs, np.float32), ae)
        buf.add(obs, a_run, r, nobs, np.zeros(n_envs, np.float32), ae)
        obs = env.current_obs()
    if ebuf.n:
        print(f"expert rollouts: {ebuf.n} transitions ({time.time() - t0:.1f}s)")
    if rscale["v"] is None:
        cfg_rs = pc.get("reward_scale", "auto")
        if cfg_rs == "auto":
            r_ref = ebuf.rew[:ebuf.n] if ebuf.n else buf.rew[:max(buf.n, 1)]
            sd = float(np.std(r_ref)) if len(r_ref) > 10 else 0.0
            rscale["v"] = 1.0 / sd if sd > 1e-6 else 1.0
        else:
            rscale["v"] = float(cfg_rs)
    RS = rscale["v"]
    for b_ in (buf, ebuf):                                   # rescale the rewards already stored (expert warm-up data)
        b_.rew[:b_.n] *= RS
    meta["reward_scale"] = RS
    print(f"reward scale x{RS:.3f} (critic targets are in units of 1/{1 / RS:.3f} bp of N_ref per step)")

    fields = ["step", "seconds", "steps_per_s", "critic_loss", "actor_loss", "bc_loss", "bc_lambda", "alpha", "q_mean", "train_ep_return", "val_return", "val_abs_inv"]
    new_log = not (a.resume and log_p.exists())
    logf = open(log_p, "a" if not new_log else "w", newline="")
    lw = csv.DictWriter(logf, fieldnames=fields)
    if new_log:
        lw.writeheader()
    best, bad, step = -1e18, 0, start_step
    ep_rets: list[float] = []
    stats: dict = {}
    obs = env.reset()
    ee, ev = pc["eval_every"], 0

    def save_ckpt(path, extra=None):
        torch.save({"agent": agent.state(), "arch": sig_now, "step": step, "meta": meta, **(extra or {})}, path)

    def evaluate_and_log(final=False):
        nonlocal best, bad
        res = quick_eval(eval_env, lambda o: agent.act(o, deterministic=True), eval_starts)
        better = res["return_mean"] > best
        if better:
            best, bad = res["return_mean"], 0
            save_ckpt(out / "policy.pt", {"val_return": res["return_mean"]})
        else:
            bad += 1
        fl = lambda v: None if v is None else float(v)  # noqa: E731
        row = {"step": step, "seconds": round(time.time() - t0, 1), "steps_per_s": round((step - start_step) / max(1e-9, time.time() - t0), 1),
               "critic_loss": fl(stats.get("critic_loss")), "actor_loss": fl(stats.get("actor_loss")), "bc_loss": fl(stats.get("bc_loss")),
               "bc_lambda": round(max(lam_floor, lam0 * (1 - step / decay_steps)), 4), "alpha": fl(stats.get("alpha")), "q_mean": fl(stats.get("q_mean")),
               "train_ep_return": float(np.mean(ep_rets[-50:])) if ep_rets else None, "val_return": res["return_mean"], "val_abs_inv": res["abs_inv_mean"]}
        lw.writerow(row); logf.flush()
        print(f"step {step:7d} | val return {res['return_mean']:8.3f} bp |z| {res['abs_inv_mean']:.2f} | train ep {row['train_ep_return']} | "
              f"{row['steps_per_s']} steps/s{' *best*' if better else ''}")
        return bad >= 20          # stop rule (c): no validation improvement for 20 evaluation rounds

    stop = False
    while step < total and not stop:
        if step < pc["learning_starts"] and a.mode == "scratch" and ebuf.n == 0:
            act = rng.uniform(-1, 1, (n_envs, 4)).astype(np.float32)
        else:
            act = agent.act(obs, deterministic=False)
        ae = expert_act(env)
        nobs, r, done, info = env.step(act)
        buf.add(obs, act, r * RS, nobs, np.zeros(n_envs, np.float32), ae)   # time-limit end is truncation, never terminal
        ep_rets.extend(info["ep_return"][done].tolist())
        obs = env.current_obs()
        step += n_envs
        if buf.n >= max(pc["batch_size"], pc["learning_starts"]):
            lam = max(lam_floor, lam0 * (1 - step / decay_steps))
            for _ in range(max(1, int(round(n_envs * pc["utd"])))):
                if ebuf.n and pc["bc"]["expert_buffer_frac"] > 0:
                    ne = int(pc["batch_size"] * pc["bc"]["expert_buffer_frac"])
                    b1, b2 = buf.sample(pc["batch_size"] - ne, rng, device), ebuf.sample(ne, rng, device)
                    batch = tuple(torch.cat([x, y]) for x, y in zip(b1, b2))
                else:
                    batch = buf.sample(pc["batch_size"], rng, device)
                stats = agent.update(batch, lam)
        if step - ev * ee >= ee:
            ev = step // ee
            stop = evaluate_and_log()
            if step % pc["checkpoint_every"] < n_envs or True:
                save_ckpt(ck_p)
    if not (out / "policy.pt").exists() or step % ee != 0:
        evaluate_and_log(final=True)
    save_ckpt(ck_p)
    meta["steps_trained"] = step
    meta["best_val_return"] = best
    meta["synthetic_data"] = meta["synthetic_data"]
    write_json(out / "policy_meta.json", meta)
    logf.close()
    print(f"[{a.mode}] done in {time.time() - t0:.0f}s ({(step - start_step) / (time.time() - t0):.0f} env-steps/s). best val return {best:.3f} bp -> {out / 'policy.pt'}")


if __name__ == "__main__":
    main()
