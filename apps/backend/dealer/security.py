from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from .errors import ApiError

ph = PasswordHasher()  # Argon2id by default
_DUMMY = ph.hash("dummy-password-for-timing")


def hash_password(pw: str) -> str:
    return ph.hash(pw)


def verify_password(hash_: str | None, pw: str) -> bool:
    """Constant-ish time even when the user does not exist (hash_ None)."""
    try:
        return ph.verify(hash_ or _DUMMY, pw) and hash_ is not None
    except (VerificationError, InvalidHashError):
        return False


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(tok: str) -> str:
    return hashlib.sha256(tok.encode()).hexdigest()


def csrf_for(secret: str, sid: str) -> str:
    return hmac.new(secret.encode(), sid.encode(), hashlib.sha256).hexdigest()


def check_password_policy(pw: str) -> str | None:
    if len(pw) < 8:
        return "Password must be at least 8 characters"
    if not any(c.isalpha() for c in pw) or not any(c.isdigit() for c in pw):
        return "Password must contain letters and digits"
    if len(pw) > 128:
        return "Password too long"
    return None


class RateLimiter:
    """Sliding-window limiter, in memory (single worker)."""

    def __init__(self) -> None:
        self.hits: dict[str, list[float]] = defaultdict(list)
        self.lock = threading.Lock()

    def check(self, key: str, limit: int, window_s: float) -> None:
        now = time.monotonic()
        with self.lock:
            h = [t for t in self.hits[key] if now - t < window_s]
            if len(h) >= limit:
                retry = int(window_s - (now - h[0])) + 1
                self.hits[key] = h
                raise ApiError("RATE_LIMITED", "Too many requests, slow down", headers={"Retry-After": str(retry)})
            h.append(now)
            self.hits[key] = h
            if len(self.hits) > 5000:
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > window_s]:
                    self.hits.pop(k, None)


limiter = RateLimiter()
