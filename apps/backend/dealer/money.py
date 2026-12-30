"""Decimal helpers and the Money column type (Numeric(24,8) on Postgres, canonical decimal text on SQLite)."""
from __future__ import annotations

from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN, ROUND_UP, InvalidOperation, getcontext

from sqlalchemy import Numeric, String
from sqlalchemy.types import TypeDecorator

getcontext().prec = 40
ZERO = Decimal(0)
ONE = Decimal(1)
Q8 = Decimal("1E-8")
BP = Decimal(10000)


def d(x) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if x is None:
        return ZERO
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x))


def parse(x) -> Decimal | None:
    try:
        v = Decimal(str(x).strip())
    except (InvalidOperation, ValueError):
        return None
    if not v.is_finite():
        return None
    return v


def q8(x) -> Decimal:
    return d(x).quantize(Q8, ROUND_HALF_EVEN)


def quant(x, step: Decimal, rounding=ROUND_DOWN) -> Decimal:
    """Quantise to a multiple of step."""
    x = d(x)
    return (x / step).to_integral_value(rounding) * step


def floor_step(x, step: Decimal) -> Decimal:
    return quant(x, step, ROUND_DOWN)


def ceil_step(x, step: Decimal) -> Decimal:
    return quant(x, step, ROUND_UP)


def fs(x, dp: int | None = None) -> str:
    """Wire format string for a Decimal. dp fixed decimals, else trimmed (min 2 dp)."""
    x = d(x)
    if dp is not None:
        return format(x.quantize(Decimal(1).scaleb(-dp), ROUND_HALF_EVEN), "f")
    s = format(q8(x), "f")
    if "." in s:
        s = s.rstrip("0")
        i = s.index(".")
        if len(s) - i - 1 < 2:
            s = s + "0" * (2 - (len(s) - i - 1))
    return s


class Money(TypeDecorator):
    impl = String(48)
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "sqlite":
            return dialect.type_descriptor(String(48))
        return dialect.type_descriptor(Numeric(24, 8))

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        v = q8(value)
        return format(v, "f") if dialect.name == "sqlite" else v

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return Decimal(str(value))
