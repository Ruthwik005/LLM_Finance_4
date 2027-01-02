"""python -m dealer.cli {seed,make-demo-data,import-bybit,create-admin}"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path


def cmd_make_demo_data(a) -> None:
    from .config import settings
    from .market.demo import make_demo_data
    out = Path(a.out) if a.out else settings.replay_dir
    files = make_demo_data(out, seed=a.seed)
    print(f"wrote {len(files)} SYNTHETIC demo files to {out} (not real market data)")


def cmd_import_bybit(a) -> None:
    from .config import settings
    from .market.bybit import import_bybit
    out = Path(a.out) if a.out else settings.replay_dir
    files = import_bybit(a.symbol, a.date, out, a.src)
    print("wrote", *[str(f) for f in files], sep="\n  ")


def _engine():
    from .config import settings
    from .engine.core import Engine
    from .market.provider import provider
    store = provider()
    eng = Engine(store)
    eng.bootstrap()
    return eng


def cmd_seed(a) -> None:
    from .config import settings
    if settings.cookie_secure or settings.registration == "closed":
        raise SystemExit("Demo credentials disabled in secure or closed deployments. Use create-admin.")
    from .security import hash_password
    from .db import SessionLocal
    from .models import User
    from sqlalchemy import select
    eng = _engine()
    users = [("demo@dealer.local", "Demo@12345", "Demo Trader", "trader"),
             ("admin@dealer.local", "Admin@12345", "Admin", "admin")]
    for email, pw, name, role in users:
        with SessionLocal() as s:
            if s.execute(select(User).where(User.email == email)).scalar_one_or_none():
                print(f"exists: {email}")
                continue
        eng.run_cmd(eng.cmd_create_user, email, name, hash_password(pw), role)
        print(f"created {role}: {email}")
    print("seed complete (local demo credentials, see README)")


def cmd_create_admin(a) -> None:
    from .security import check_password_policy, hash_password
    pw = a.password or getpass.getpass("Password: ")
    msg = check_password_policy(pw)
    if msg:
        sys.exit(msg)
    eng = _engine()
    eng.run_cmd(eng.cmd_create_user, a.email.strip().lower(), a.name, hash_password(pw), "admin")
    print(f"created admin {a.email}")


def main() -> None:
    p = argparse.ArgumentParser(prog="dealer.cli")
    sp = p.add_subparsers(dest="cmd", required=True)
    s1 = sp.add_parser("seed", help="create schema, house capital/opening inventory and demo users")
    s1.set_defaults(fn=cmd_seed)
    s2 = sp.add_parser("make-demo-data", help="generate deterministic SYNTHETIC replay parquet")
    s2.add_argument("--out"); s2.add_argument("--seed", type=int, default=7)
    s2.set_defaults(fn=cmd_make_demo_data)
    s3 = sp.add_parser("import-bybit", help="import Bybit ob500 + trades (via the ai_models converter) into backend replay parquet with 5 book levels")
    s3.add_argument("--symbol", required=True, help="e.g. BTCUSDT"); s3.add_argument("--date", required=True)
    s3.add_argument("--out"); s3.add_argument("--src", help="converter --backend-out directory to import from (default: artifacts/replay)")
    s3.set_defaults(fn=cmd_import_bybit)
    s4 = sp.add_parser("create-admin", help="create an admin user")
    s4.add_argument("--email", required=True); s4.add_argument("--password"); s4.add_argument("--name", default="Admin")
    s4.set_defaults(fn=cmd_create_admin)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
