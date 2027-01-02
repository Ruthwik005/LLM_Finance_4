from __future__ import annotations

import hashlib
import json

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from ..config import settings
from ..db import SessionLocal, now_ms
from ..errors import ApiError
from ..models import SessionRow, User
from ..security import csrf_for, token_hash

COOKIE = "dealer_session"


def get_db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


def get_engine(request: Request):
    eng = request.app.state.engine
    if eng is None or not eng.ready:
        raise ApiError("MARKET_UNAVAILABLE", "Engine is starting")
    return eng


class Ctx:
    def __init__(self, user: User, sess: SessionRow):
        self.user, self.sess = user, sess

    @property
    def csrf(self) -> str:
        return csrf_for(self.sess.csrf_secret, self.sess.token_hash)


def lookup_session(db: Session, token: str | None, touch: bool = True) -> tuple[User, SessionRow]:
    if not token:
        raise ApiError("UNAUTHENTICATED", "Please sign in")
    row = db.get(SessionRow, token_hash(token))
    now = now_ms()
    if row is None or row.expires_ms < now:
        raise ApiError("UNAUTHENTICATED", "Session expired, please sign in again")
    user = db.get(User, row.user_id)
    if user is None:
        raise ApiError("UNAUTHENTICATED", "Please sign in")
    idle_ms = int(settings.admin_idle_minutes * 60_000)
    if row.is_admin and now - row.last_seen_ms > idle_ms:
        db.delete(row)
        db.commit()
        raise ApiError("UNAUTHENTICATED", "Admin session timed out")
    if user.status == "disabled":
        raise ApiError("FORBIDDEN", "This account is disabled")
    if touch and now - row.last_seen_ms > 20_000:
        row.last_seen_ms = now
        user.last_seen_ms = now
        db.commit()
    return user, row


def current(request: Request, db: Session = Depends(get_db)) -> Ctx:
    user, row = lookup_session(db, request.cookies.get(COOKIE))
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        tok = request.headers.get("X-CSRF-Token", "")
        import hmac
        if not tok or not hmac.compare_digest(tok, csrf_for(row.csrf_secret, row.token_hash)):
            raise ApiError("CSRF_FAILED", "Missing or invalid CSRF token")
    db.commit()      # end the read transaction now: do not hold a pooled connection while waiting on the engine
    return Ctx(user, row)


def trader(ctx: Ctx = Depends(current)) -> Ctx:
    return ctx


def trader_only(ctx: Ctx = Depends(current)) -> Ctx:
    """Endpoints that touch an account (admins have none)."""
    if ctx.user.role != "trader":
        raise ApiError("FORBIDDEN", "Trader account required")
    return ctx


def admin(ctx: Ctx = Depends(current)) -> Ctx:
    if ctx.user.role != "admin":
        raise ApiError("FORBIDDEN", "Admin access required")
    return ctx


def body_hash(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "?"
