from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _b(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


class Settings:
    def __init__(self) -> None:
        self.database_url = os.environ.get("DATABASE_URL", "sqlite:///./dealer.db")
        self.replay_dir = Path(os.environ.get("REPLAY_DIR", str(REPO_ROOT / "artifacts" / "replay")))
        self.models_dir = Path(os.environ.get("MODELS_DIR", str(REPO_ROOT / "artifacts" / "models")))
        self.registration = os.environ.get("REGISTRATION", "open").lower()
        self.cookie_secure = _b("COOKIE_SECURE", False)
        self.allowed_origins = [
            o.strip() for o in os.environ.get(
                "ALLOWED_ORIGINS",
                "http://localhost:5174,http://127.0.0.1:5174,http://localhost:5173,http://localhost:8000,http://127.0.0.1:8000",
            ).split(",") if o.strip()
        ]
        self.autoplay = _b("AUTOPLAY", True)
        self.default_speed = int(os.environ.get("DEFAULT_SPEED", "1"))
        self.session_hours = float(os.environ.get("SESSION_TTL_HOURS", "24"))
        self.admin_idle_minutes = float(os.environ.get("ADMIN_IDLE_MINUTES", "30"))
        self.starting_funds = os.environ.get("STARTING_FUNDS", "100000")
        self.capital0 = os.environ.get("HOUSE_CAPITAL", "1000000")
        self.replay_seed = int(os.environ.get("REPLAY_SEED", "42"))
        self.login_max_failures = int(os.environ.get("LOGIN_MAX_FAILURES", "5"))
        self.lock_minutes = int(os.environ.get("LOCK_MINUTES", "15"))
        # rate limits (in memory, per process). RL_* are requests per minute per client IP / admin.
        self.rl_login_per_min = int(os.environ.get("RL_LOGIN_PER_MIN", "20"))
        self.rl_register_per_min = int(os.environ.get("RL_REGISTER_PER_MIN", "10"))
        self.rl_kill_per_min = int(os.environ.get("RL_KILL_PER_MIN", "5"))
        self.max_orders_per_min = int(os.environ.get("MAX_ORDERS_PER_MIN", "30"))   # default for a FRESH db; then PUT /admin/limits
        self.rule = os.getenv("RULE_VARIANT", "ltiic")
        self.gamma = float(os.getenv("RESERVATION_GAMMA", "0.01"))
        self.horizon_min = float(os.getenv("RESERVATION_MINUTES", "1"))
        if self.rule not in ("ltiic", "adaptive", "foic") or not 0 <= self.gamma <= 1 or not 0 < self.horizon_min <= 60:
            raise ValueError("invalid reservation parameters")
        self.log_level = os.environ.get("LOG_LEVEL", "INFO")


settings = Settings()


def bounded(name, default, low, high):
    value = int(os.getenv(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} outside [{low}, {high}]")
    return value


class FeedConfig:
    mode = os.getenv("MARKET_DATA_MODE", "replay")
    symbol = os.getenv("MARKET_SYMBOL", "BTCUSDT")
    depth = int(os.getenv("BOOK_DEPTH", "1000"))
    timeout = bounded("WS_TIMEOUT_S", 10, 2, 60)
    retry = bounded("WS_RECONNECT_S", 3, 1, 60)
    stale = bounded("MARKET_STALE_MS", 2000, 1000, 10000)
    interval = bounded("AGGREGATION_MS", 500, 500, 500)
    if mode not in ("live", "replay", "demo") or depth not in (50, 200, 1000) or symbol != "BTCUSDT":
        raise ValueError("Unsupported market mode, Bybit depth or instrument")


feed = FeedConfig()
