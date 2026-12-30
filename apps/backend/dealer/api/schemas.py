from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..instruments import INSTRUMENTS

Dec = Annotated[Decimal, Field(allow_inf_nan=False)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RegisterIn(Strict):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=200)
    display_name: str = Field(min_length=1, max_length=80)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or v.startswith("@") or v.endswith("@") or " " in v:
            raise ValueError("invalid email")
        return v


class LoginIn(Strict):
    email: str = Field(max_length=254)
    password: str = Field(max_length=200)


class OrderBase(Strict):
    symbol: str
    side: Literal["BUY", "SELL"]
    type: Literal["MARKET", "LIMIT"]
    qty: Dec = Field(gt=0, lt=Decimal("1e12"))
    limit_price: Dec | None = Field(default=None, gt=0, lt=Decimal("1e12"))
    tolerance_bp: Dec = Field(default=Decimal(25), ge=0, le=100)

    @field_validator("symbol")
    @classmethod
    def _sym(cls, v: str) -> str:
        v = v.upper()
        if v not in INSTRUMENTS:
            raise ValueError("unknown symbol")
        return v

    @field_validator("limit_price")
    @classmethod
    def _lp(cls, v, info):
        return v


class PreviewIn(OrderBase):
    quote_version: int | None = None


class OrderIn(OrderBase):
    quote_version: int | None = None


class WatchlistIn(Strict):
    symbols: list[str] = Field(max_length=20)


class CapitalIn(Strict):
    amount: Dec = Field(gt=0, lt=Decimal("1e12"))
    type: Literal["deposit", "withdraw"]
    reason: str = Field(min_length=1, max_length=300)


class KillIn(Strict):
    reason: str = Field(min_length=1, max_length=300)
    password: str


class RestockIn(Strict):
    symbol: str
    qty: Dec = Field(gt=0, lt=Decimal("1e12"))


class LimitsIn(Strict):
    limits: dict
    reason: str = Field(min_length=1, max_length=300)


class QuoterIn(Strict):
    mode: Literal["model", "rule"]


class ReplayIn(Strict):
    action: Literal["play", "pause", "restart", "speed"]
    speed: int | None = Field(default=None, ge=1, le=20)
    reset_users: bool = False        # only for action=restart: re-fund all traders (default: balances are kept)


class NewsToggleIn(Strict):
    on: bool


class FlagIn(Strict):
    note: str = Field(default="", max_length=500)
