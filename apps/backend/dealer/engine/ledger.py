"""Double-entry ledger. Every journal balances per unit class (VUSD and UNIT). Insert-only."""
from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import now_ms
from ..models import (Account, HouseInventory, HouseState, Holding, LedgerAccount, LedgerEntry, LedgerJournal)
from ..money import ZERO, d, q8

_CREDIT_NORMAL = ("HOUSE:CAPITAL", "HOUSE:FEES_INCOME", "HOUSE:TRADING_PNL", "HOUSE:ROLLOVER_REVAL",
                  "SYSTEM:USER_FUNDING", "SYSTEM:ROLLOVER_REVAL_USERS", "MARKET:UNITS")
_USER_CASH = re.compile(r"^USER:(\d+):CASH$")


def unit_of(code: str) -> str:
    if ":HOLDINGS:" in code or code.startswith("HOUSE:INVENTORY_UNITS") or code.startswith("MARKET:UNITS"):
        return "UNIT"
    return "VUSD"


def normal_side(code: str) -> str:
    if code.startswith(_CREDIT_NORMAL) or code.endswith(":REALISED_PNL"):
        return "credit"
    return "debit"


class LedgerError(Exception):
    pass


_cache: dict[str, int] = {}


def clear_cache() -> None:
    _cache.clear()


def account_id(s: Session, code: str) -> int:
    if code in _cache:
        return _cache[code]
    row = s.execute(select(LedgerAccount).where(LedgerAccount.code == code)).scalar_one_or_none()
    if row is None:
        m = re.match(r"^USER:(\d+):", code)
        row = LedgerAccount(code=code, unit=unit_of(code), normal_side=normal_side(code),
                            owner_user_id=int(m.group(1)) if m else None)
        s.add(row)
        s.flush()
    _cache[code] = row.id
    return row.id


def post(s: Session, kind: str, entries: list[tuple[str, Decimal, Decimal]], *, ref_type: str | None = None,
         ref_id: str | None = None, run_id: int = 1, replay_ts_ms: int = 0) -> int:
    """entries: (account_code, debit, credit). Raises if unbalanced per unit class."""
    sums: dict[str, Decimal] = defaultdict(lambda: ZERO)
    clean = []
    for code, dr, cr in entries:
        dr, cr = q8(dr), q8(cr)
        if dr < 0 or cr < 0:
            raise LedgerError(f"negative amount in {code}")
        if dr == 0 and cr == 0:
            continue
        if dr != 0 and cr != 0:
            raise LedgerError(f"entry {code} has both sides")
        u = unit_of(code)
        sums[u] += dr - cr
        clean.append((code, dr, cr))
    for u, v in sums.items():
        if v != 0:
            raise LedgerError(f"journal {kind} unbalanced in {u}: {v}")
    j = LedgerJournal(kind=kind, ref_type=ref_type, ref_id=ref_id, run_id=run_id, replay_ts_ms=replay_ts_ms,
                      created_ms=now_ms())
    s.add(j)
    s.flush()
    for code, dr, cr in clean:
        aid = account_id(s, code)
        bal = None
        if _USER_CASH.match(code):
            last = s.execute(select(LedgerEntry.balance_after).where(LedgerEntry.account_id == aid)
                             .order_by(LedgerEntry.id.desc()).limit(1)).scalar_one_or_none()
            bal = (last or ZERO) + dr - cr
        s.add(LedgerEntry(journal_id=j.id, account_id=aid, debit=dr, credit=cr, balance_after=bal))
    s.flush()
    return j.id


def balances(s: Session) -> tuple[dict[str, Decimal], dict[int, dict[str, Decimal]]]:
    """Returns (code -> debit-credit balance, journal_id -> {unit: sum})."""
    accts = {a.id: a for a in s.execute(select(LedgerAccount)).scalars()}
    bal: dict[str, Decimal] = defaultdict(lambda: ZERO)
    jb: dict[int, dict[str, Decimal]] = defaultdict(lambda: defaultdict(lambda: ZERO))
    for jid, aid, dr, cr in s.execute(select(LedgerEntry.journal_id, LedgerEntry.account_id, LedgerEntry.debit,
                                              LedgerEntry.credit)):
        a = accts[aid]
        bal[a.code] += dr - cr
        jb[jid][a.unit] += dr - cr
    return dict(bal), jb


def reconcile(s: Session) -> dict:
    """Compare cached projections with the ledger and verify every journal balances."""
    bal, jb = balances(s)
    problems: list[str] = []
    for jid, units in jb.items():
        for u, v in units.items():
            if v != 0:
                problems.append(f"journal {jid} unbalanced in {u}: {v}")
    for a in s.execute(select(Account)).scalars():
        lb = bal.get(f"USER:{a.user_id}:CASH", ZERO)
        if lb != a.cash:
            problems.append(f"user {a.user_id} cash cache {a.cash} != ledger {lb}")
    for h in s.execute(select(Holding)).scalars():
        lq = bal.get(f"USER:{h.user_id}:HOLDINGS:{h.symbol}", ZERO)
        lc = bal.get(f"USER:{h.user_id}:HOLDINGS_COST", None)
        if lq != h.qty:
            problems.append(f"user {h.user_id} {h.symbol} qty cache {h.qty} != ledger {lq}")
    # user cost basis is a single account across symbols
    cost_by_user: dict[int, Decimal] = defaultdict(lambda: ZERO)
    for h in s.execute(select(Holding)).scalars():
        cost_by_user[h.user_id] += h.cost
    for uid, c in cost_by_user.items():
        lc = bal.get(f"USER:{uid}:HOLDINGS_COST", ZERO)
        if lc != c:
            problems.append(f"user {uid} holdings cost cache {c} != ledger {lc}")
    hs = s.get(HouseState, 1)
    if hs is not None and bal.get("HOUSE:CASH", ZERO) != hs.cash:
        problems.append(f"house cash cache {hs.cash} != ledger {bal.get('HOUSE:CASH', ZERO)}")
    for hi in s.execute(select(HouseInventory)).scalars():
        if bal.get(f"HOUSE:INVENTORY_UNITS:{hi.symbol}", ZERO) != hi.qty:
            problems.append(f"house {hi.symbol} units cache {hi.qty} != ledger {bal.get(f'HOUSE:INVENTORY_UNITS:{hi.symbol}', ZERO)}")
        if bal.get(f"HOUSE:INVENTORY_VALUE:{hi.symbol}", ZERO) != hi.value:
            problems.append(f"house {hi.symbol} value cache {hi.value} != ledger {bal.get(f'HOUSE:INVENTORY_VALUE:{hi.symbol}', ZERO)}")
    # money conservation: all VUSD balances must sum to zero (every journal balances)
    vusd_total = sum((v for k, v in bal.items() if unit_of(k) == "VUSD"), ZERO)
    if vusd_total != 0:
        problems.append(f"VUSD ledger total {vusd_total} != 0")
    return {"ok": not problems, "problems": problems[:20], "journals": len(jb), "balances": bal}
