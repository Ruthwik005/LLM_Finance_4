"""Optional adapter to ai_models.serving.load_quoter with a hard timeout (worker thread)."""
from __future__ import annotations

import json
import logging
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from pathlib import Path

from ..config import REPO_ROOT, settings
from ..instruments import INSTRUMENTS, SYMBOLS

log = logging.getLogger("dealer.model")


def _ensure_path() -> None:
    p = str(REPO_ROOT)
    if p not in sys.path:
        sys.path.append(p)


def norm_news(mc: dict) -> dict:
    """News block of a model card; older cards (no 'news') are treated as scope none / disabled."""
    n = mc.get("news") if isinstance(mc.get("news"), dict) else {}
    scope = n.get("scope") if n.get("scope") in ("market_wide", "matched", "none") else "none"
    enabled = bool(n.get("enabled")) and scope != "none"
    return {"enabled": enabled, "scope": scope if enabled else "none", "source": str(n.get("source") or ""),
            "backend": str(n.get("backend") or "")}


def card_news(model_id: str | None) -> dict:
    if model_id:
        try:
            return norm_news(json.loads((settings.models_dir / model_id / "model_card.json").read_text()))
        except Exception:  # noqa: BLE001
            pass
    return norm_news({})


def scan_models() -> list[dict]:
    out = []
    root = settings.models_dir
    if root.exists():
        for card in sorted(root.glob("*/model_card.json")):
            try:
                mc = json.loads(card.read_text())
            except Exception:  # noqa: BLE001
                continue
            out.append({"id": card.parent.name, "name": mc.get("name", card.parent.name), "kind": mc.get("kind", "model"),
                        "created": mc.get("created"), "metrics": mc.get("metrics", {}),
                        "path": str(card.parent), "version": mc.get("version", ""), "news": norm_news(mc)})
    return out


class ModelHolder:
    """Holds one loaded quoter instance PER SYMBOL (the serving quoter keeps per-instrument rolling state and is not
    thread-safe). predict() never blocks the engine longer than the timeout; a timed-out call finishes on its worker
    thread and the next call for that symbol waits for the per-instance lock."""

    def __init__(self) -> None:
        self.quoters: dict[str, object] = {}
        self.model_id: str | None = None
        self.trained_for: set[str] | None = None     # backend symbols the model card says it was trained on (None = any)
        self.load_error: str | None = None
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="model")
        self.last_latency_ms = 0.0
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    @property
    def quoter(self):
        return next(iter(self.quoters.values()), None)

    @property
    def loaded(self) -> bool:
        return bool(self.quoters)

    @property
    def version(self) -> str:
        q = self.quoter
        return getattr(q, "version", None) or self.model_id or "model"

    def load(self, model_id: str) -> tuple[bool, str]:
        """Blocking (imports torch, reads weights): call from a worker thread / startup, never from the event loop."""
        _ensure_path()
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", model_id or ""):
            self.load_error = "invalid model id"
            return False, self.load_error
        d = settings.models_dir / model_id
        if not (d / "model_card.json").exists():
            self.load_error = f"model '{model_id}' not found"
            return False, self.load_error
        try:
            from ai_models.serving import load_quoter  # type: ignore
        except Exception as e:  # noqa: BLE001
            self.load_error = f"ai_models.serving unavailable: {e}"
            return False, self.load_error
        try:
            qs = {sym: load_quoter(str(d)) for sym in SYMBOLS}
        except Exception as e:  # noqa: BLE001
            self.load_error = f"load_quoter failed: {e}"
            return False, self.load_error
        vs = next(iter(qs.values())).card["data"]["symbol"]
        trained = {k for k, v in INSTRUMENTS.items() if v.venue_symbol == vs or k == vs}
        if not trained:
            return False, "Unknown model instrument"
        with self._lock:
            self.trained_for = trained
            self.quoters, self.model_id, self.load_error = qs, model_id, None
            self._locks = {sym: threading.Lock() for sym in qs}
        return True, "ok"

    def unload(self) -> None:
        with self._lock:
            self.quoters, self.model_id, self._locks, self.trained_for = {}, None, {}, None

    def reset(self) -> None:
        """Clear per-instrument rolling state (replay restart / new session)."""
        for sym, q in list(self.quoters.items()):
            fn = getattr(q, "reset", None)
            if fn is not None:
                lk = self._locks.get(sym)
                if lk is None or not lk.acquire(timeout=0.5):   # a timed-out predict may still be running
                    log.warning("model reset skipped for %s (busy)", sym)
                    continue
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    log.exception("model reset failed")
                finally:
                    lk.release()

    def _call(self, sym: str, state: dict) -> tuple[dict, float]:
        q, lk = self.quoters.get(sym), self._locks.get(sym)
        if q is None or lk is None:
            raise RuntimeError("model not loaded")
        with lk:
            t = time.perf_counter()
            out = q.predict(state)
            ms = (time.perf_counter() - t) * 1000
        self.last_latency_ms = ms
        return out, ms

    def busy(self, sym: str) -> bool:
        lk = self._locks.get(sym)
        return lk is not None and lk.locked()

    def submit(self, sym: str, state: dict):
        return self.pool.submit(self._call, sym, state)

    @staticmethod
    def validate(out) -> str | None:
        """None if usable. Also normalises out['signals'] in place (drops it when malformed)."""
        try:
            if not isinstance(out, dict):
                return "model returned a non-dict"
            for k in ("center_bp", "half_spread_bp", "bid_split", "ask_split"):
                v = float(out[k])
                if not math.isfinite(v):
                    return f"non-finite {k}"
            if out.get("degraded") or len(out["private"]) != 6 or not all(math.isfinite(v) for v in out["private"]):
                return "invalid policy state"
            sig = out.get("signals")
            if sig is not None:
                clean = {}
                try:
                    for hz, p in sig.items():
                        vals = {k: float(p[k]) for k in ("up", "flat", "down")}
                        if all(math.isfinite(v) and -1e-6 <= v <= 1 + 1e-6 for v in vals.values()):
                            clean[str(hz)] = vals
                except Exception:  # noqa: BLE001
                    clean = {}
                if len(clean) != 4 or any(abs(sum(p.values())-1) > 1e-4 for p in clean.values()):
                    return "invalid signal probabilities"
                if clean:
                    out["signals"] = clean
                else:
                    out.pop("signals", None)
        except Exception as e:  # noqa: BLE001
            return f"invalid output: {e}"
        return None
