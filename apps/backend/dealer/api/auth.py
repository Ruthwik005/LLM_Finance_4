from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.exc import IntegrityError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import now_ms
from ..errors import ApiError
from ..models import SessionRow, User
from ..security import (check_password_policy, hash_password, limiter, new_token, token_hash, verify_password)
from .deps import COOKIE, Ctx, client_ip, current, get_db, get_engine
from .schemas import LoginIn, RegisterIn

router = APIRouter(prefix="/auth", tags=["auth"])


def user_dict(u: User) -> dict:
    return {"id": u.id, "email": u.email, "display_name": u.display_name, "role": u.role,
            "created_at_ms": u.created_at_ms}


@router.post("/register", status_code=201)
async def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    if settings.registration != "open":
        raise ApiError("FORBIDDEN", "Registration is closed")
    limiter.check(f"reg:{client_ip(request)}", settings.rl_register_per_min, 60)
    msg = check_password_policy(body.password)
    if msg:
        raise ApiError("VALIDATION_ERROR", msg)
    eng = get_engine(request)
    existing = db.execute(select(User).where(User.email == body.email)).scalar_one_or_none()
    if existing is not None:
        # enumeration-safe: same response shape/status as success; nothing is created
        await run_in_threadpool(hash_password, body.password)
        return {"user": {"id": 0, "email": body.email, "display_name": body.display_name.strip(), "role": "trader",
                         "created_at_ms": now_ms()}}
    ph = await run_in_threadpool(hash_password, body.password)      # Argon2 must not block the engine's event loop
    try:
        u = await eng.call(eng.cmd_create_user, body.email, body.display_name.strip(), ph)
    except IntegrityError:        # lost a race with a concurrent registration of the same email: stay enumeration-safe
        return {"user": {"id": 0, "email": body.email, "display_name": body.display_name.strip(), "role": "trader",
                         "created_at_ms": now_ms()}}
    return {"user": user_dict(u)}


@router.post("/login")
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    ip = client_ip(request)
    limiter.check(f"login:{ip}", settings.rl_login_per_min, 60)
    email = body.email.strip().lower()
    u = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    now = now_ms()
    if u is not None and u.locked_until_ms > now:
        verify_password(u.password_hash, body.password)
        raise ApiError("ACCOUNT_LOCKED", "Too many failed attempts. Try again in a few minutes.",
                       headers={"Retry-After": str((u.locked_until_ms - now) // 1000 + 1)})
    ok = verify_password(u.password_hash if u else None, body.password)
    if not ok:
        if u is not None:
            u.failed_logins += 1
            if u.failed_logins >= settings.login_max_failures:
                u.locked_until_ms = now + settings.lock_minutes * 60_000
                u.failed_logins = 0
            db.commit()
        raise ApiError("UNAUTHENTICATED", "Invalid email or password")
    if u.status == "disabled":
        raise ApiError("UNAUTHENTICATED", "Invalid email or password")
    u.failed_logins = 0
    u.locked_until_ms = 0
    tok = new_token()
    ttl = int(settings.session_hours * 3_600_000)
    row = SessionRow(token_hash=token_hash(tok), user_id=u.id, csrf_secret=new_token(), created_ms=now,
                     last_seen_ms=now, expires_ms=now + ttl, is_admin=u.role == "admin")
    db.add(row)
    u.last_seen_ms = now
    db.commit()
    response.set_cookie(COOKIE, tok, httponly=True, samesite="lax", secure=settings.cookie_secure,
                        max_age=ttl // 1000, path="/")
    ctx = Ctx(u, row)
    return {"user": user_dict(u), "csrf_token": ctx.csrf}


@router.post("/logout")
def logout(response: Response, ctx: Ctx = Depends(current), db: Session = Depends(get_db)):
    r = db.get(SessionRow, ctx.sess.token_hash)
    if r is not None:
        db.delete(r)
        db.commit()
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/me")
def me(ctx: Ctx = Depends(current)):
    return {"user": user_dict(ctx.user), "csrf_token": ctx.csrf}
