from __future__ import annotations

from decimal import Decimal

from sqlalchemy import JSON, BigInteger, Boolean, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base
from .money import Money, ZERO


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(80))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16), default="trader")
    status: Mapped[str] = mapped_column(String(16), default="active")  # active|disabled
    failed_logins: Mapped[int] = mapped_column(Integer, default=0)
    locked_until_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    created_at_ms: Mapped[int] = mapped_column(BigInteger)
    last_seen_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    resets_json: Mapped[list] = mapped_column(JSON, default=list)  # wall ms of funds resets


class SessionRow(Base):
    __tablename__ = "sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    csrf_secret: Mapped[str] = mapped_column(String(64))
    created_ms: Mapped[int] = mapped_column(BigInteger)
    last_seen_ms: Mapped[int] = mapped_column(BigInteger)
    expires_ms: Mapped[int] = mapped_column(BigInteger)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)


class Account(Base):
    __tablename__ = "accounts"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    cash: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    reserved: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    starting_funds: Mapped[Decimal] = mapped_column(Money, default=ZERO)


class Holding(Base):
    __tablename__ = "holdings"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(8), primary_key=True)
    qty: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    reserved_qty: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    cost: Mapped[Decimal] = mapped_column(Money, default=ZERO)  # total cost basis (VUSD)


class Watchlist(Base):
    __tablename__ = "watchlist"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(8), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, default=0)


class Order(Base):
    __tablename__ = "orders"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    symbol: Mapped[str] = mapped_column(String(8))
    side: Mapped[str] = mapped_column(String(4))
    type: Mapped[str] = mapped_column(String(8))
    qty: Mapped[Decimal] = mapped_column(Money)
    limit_price: Mapped[Decimal | None] = mapped_column(Money, nullable=True)
    tolerance_bp: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    status: Mapped[str] = mapped_column(String(16))
    filled_qty: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    notional_filled: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    fee: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    reason_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reason_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    quote_version_seen: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    ref_best: Mapped[Decimal | None] = mapped_column(Money, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    engine_seq: Mapped[int] = mapped_column(BigInteger, unique=True)
    run_id: Mapped[int] = mapped_column(Integer, default=1)
    session_no: Mapped[int] = mapped_column(Integer, default=0)
    reserved_amount: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    created_ms: Mapped[int] = mapped_column(BigInteger, index=True)
    updated_ms: Mapped[int] = mapped_column(BigInteger)
    replay_ts_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    __table_args__ = (UniqueConstraint("user_id", "idempotency_key", name="uq_order_idem"),
                      Index("ix_orders_status", "status"))


class OrderEvent(Base):
    __tablename__ = "order_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(String(36), index=True)
    t_ms: Mapped[int] = mapped_column(BigInteger)
    event: Mapped[str] = mapped_column(String(32))
    detail: Mapped[str] = mapped_column(Text, default="")


class Fill(Base):
    __tablename__ = "fills"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(String(36), index=True)
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    symbol: Mapped[str] = mapped_column(String(8))
    side: Mapped[str] = mapped_column(String(4))  # user side
    level: Mapped[int] = mapped_column(Integer)
    qty: Mapped[Decimal] = mapped_column(Money)
    price: Mapped[Decimal] = mapped_column(Money)
    fee: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    mid_at_fill: Mapped[Decimal] = mapped_column(Money)
    spread_earned: Mapped[Decimal] = mapped_column(Money)
    quote_version: Mapped[int] = mapped_column(BigInteger)
    quote_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_id: Mapped[int] = mapped_column(Integer)
    session_no: Mapped[int] = mapped_column(Integer)
    hist_ts_ms: Mapped[int] = mapped_column(BigInteger)
    display_ts_ms: Mapped[int] = mapped_column(BigInteger)
    created_ms: Mapped[int] = mapped_column(BigInteger, index=True)
    flagged: Mapped[bool] = mapped_column(Boolean, default=False)
    flag_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    fields_json: Mapped[dict] = mapped_column(JSON, default=dict)  # stored explanation inputs (never recomputed)


class Quote(Base):
    """Quote versions are persisted lazily: only when a fill used them."""
    __tablename__ = "quotes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(8))
    version: Mapped[int] = mapped_column(BigInteger)
    run_id: Mapped[int] = mapped_column(Integer)
    hist_ts_ms: Mapped[int] = mapped_column(BigInteger)
    mid_ref: Mapped[Decimal] = mapped_column(Money)
    source: Mapped[str] = mapped_column(String(12))
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    data_json: Mapped[dict] = mapped_column(JSON, default=dict)
    __table_args__ = (UniqueConstraint("symbol", "version", "run_id", "hist_ts_ms", name="uq_quote"),)


class TradeMarkout(Base):
    __tablename__ = "trade_markouts"
    fill_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    horizon_s: Mapped[int] = mapped_column(Integer, primary_key=True)
    mid_after: Mapped[Decimal | None] = mapped_column(Money, nullable=True)
    markout: Mapped[Decimal | None] = mapped_column(Money, nullable=True)
    final: Mapped[bool] = mapped_column(Boolean, default=False)


class HouseState(Base):
    __tablename__ = "house_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cash: Mapped[Decimal] = mapped_column(Money, default=ZERO)


class HouseInventory(Base):
    __tablename__ = "house_inventory"
    symbol: Mapped[str] = mapped_column(String(8), primary_key=True)
    qty: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    value: Mapped[Decimal] = mapped_column(Money, default=ZERO)  # moving-average cost basis total


class LedgerAccount(Base):
    __tablename__ = "ledger_accounts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(80), unique=True)
    unit: Mapped[str] = mapped_column(String(8))
    normal_side: Mapped[str] = mapped_column(String(8))
    owner_user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class LedgerJournal(Base):
    __tablename__ = "ledger_journals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(24))
    ref_type: Mapped[str | None] = mapped_column(String(16), nullable=True)
    ref_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    run_id: Mapped[int] = mapped_column(Integer, default=1)
    replay_ts_ms: Mapped[int] = mapped_column(BigInteger, default=0)
    created_ms: Mapped[int] = mapped_column(BigInteger)


class LedgerEntry(Base):
    __tablename__ = "ledger_entries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    journal_id: Mapped[int] = mapped_column(ForeignKey("ledger_journals.id"), index=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("ledger_accounts.id"), index=True)
    debit: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    credit: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    balance_after: Mapped[Decimal | None] = mapped_column(Money, nullable=True)  # user cash accounts only


class CapitalEvent(Base):
    __tablename__ = "capital_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    t_ms: Mapped[int] = mapped_column(BigInteger)
    type: Mapped[str] = mapped_column(String(10))
    amount: Mapped[Decimal] = mapped_column(Money)
    admin: Mapped[str] = mapped_column(String(255))
    reason: Mapped[str] = mapped_column(Text, default="")
    journal_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class RestockEvent(Base):
    __tablename__ = "restock_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    t_ms: Mapped[int] = mapped_column(BigInteger)
    symbol: Mapped[str] = mapped_column(String(8))
    kind: Mapped[str] = mapped_column(String(10))  # opening|restock|destock
    qty: Mapped[Decimal] = mapped_column(Money)
    price: Mapped[Decimal] = mapped_column(Money)
    fee: Mapped[Decimal] = mapped_column(Money)
    cost: Mapped[Decimal] = mapped_column(Money)
    attribution_cost: Mapped[Decimal] = mapped_column(Money, default=ZERO)
    journal_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_id: Mapped[int] = mapped_column(Integer, default=1)


class EngineState(Base):
    __tablename__ = "engine_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(Integer, default=1)
    run_seed: Mapped[int] = mapped_column(Integer, default=42)
    session_order: Mapped[list] = mapped_column(JSON, default=list)
    session_no: Mapped[int] = mapped_column(Integer, default=0)  # sessions completed in this run (also display day offset)
    idx: Mapped[int] = mapped_column(Integer, default=0)
    speed: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(10), default="paused")
    quoter_mode: Mapped[str] = mapped_column(String(10), default="rule")
    active_model: Mapped[str | None] = mapped_column(String(80), nullable=True)
    kill_switch: Mapped[bool] = mapped_column(Boolean, default=False)
    risk_halt: Mapped[str | None] = mapped_column(String(120), nullable=True)
    news_on: Mapped[bool] = mapped_column(Boolean, default=True)
    engine_seq: Mapped[int] = mapped_column(BigInteger, default=0)
    acc_json: Mapped[dict] = mapped_column(JSON, default=dict)  # P&L attribution accumulators + last mids
    session_open_json: Mapped[dict] = mapped_column(JSON, default=dict)
    limits_json: Mapped[dict] = mapped_column(JSON, default=dict)
    versions_json: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_ms: Mapped[int] = mapped_column(BigInteger, default=0)


class PnlSnapshot(Base):
    __tablename__ = "pnl_snapshots"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(Integer)
    session_no: Mapped[int] = mapped_column(Integer)
    display_ts_ms: Mapped[int] = mapped_column(BigInteger)
    wall_ms: Mapped[int] = mapped_column(BigInteger)
    spread: Mapped[Decimal] = mapped_column(Money)
    inv_effect: Mapped[Decimal] = mapped_column(Money)
    fees: Mapped[Decimal] = mapped_column(Money)
    restock_cost: Mapped[Decimal] = mapped_column(Money)
    seam: Mapped[Decimal] = mapped_column(Money)
    net: Mapped[Decimal] = mapped_column(Money)
    equity: Mapped[Decimal] = mapped_column(Money)
    inv_value: Mapped[Decimal] = mapped_column(Money)
    inv_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    t_ms: Mapped[int] = mapped_column(BigInteger)
    severity: Mapped[str] = mapped_column(String(10))
    kind: Mapped[str] = mapped_column(String(40))
    message: Mapped[str] = mapped_column(Text)
    ack_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ack_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    t_ms: Mapped[int] = mapped_column(BigInteger)
    actor: Mapped[str] = mapped_column(String(255))
    action: Mapped[str] = mapped_column(String(64))
    entity: Mapped[str | None] = mapped_column(String(80), nullable=True)
    before_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    after_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)


class IdempotencyKey(Base):
    __tablename__ = "idempotency_keys"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(64))
    scope: Mapped[str] = mapped_column(String(32))
    user_id: Mapped[int] = mapped_column(Integer)
    request_hash: Mapped[str] = mapped_column(String(64))
    response_json: Mapped[dict] = mapped_column(JSON)
    created_ms: Mapped[int] = mapped_column(BigInteger)
    __table_args__ = (UniqueConstraint("scope", "user_id", "key", name="uq_idem"),)


class EngineEvent(Base):
    __tablename__ = "engine_events"
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(String(24))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    wall_ms: Mapped[int] = mapped_column(BigInteger)


class MarketDataSession(Base):
    __tablename__ = "market_data_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    source: Mapped[str] = mapped_column(String(80))
    mode: Mapped[str] = mapped_column(String(16))
    symbol: Mapped[str] = mapped_column(String(64))
    start_ms: Mapped[int] = mapped_column(BigInteger)
    end_ms: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(40))


class MarketDataHealth(Base):
    __tablename__ = "market_data_health"
    session_id: Mapped[str] = mapped_column(ForeignKey("market_data_sessions.id"), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(64))
    updated_ms: Mapped[int] = mapped_column(BigInteger)
    age_ms: Mapped[int] = mapped_column(BigInteger)
    gaps: Mapped[int]
    reconnects: Mapped[int]
    healthy: Mapped[bool]
    details: Mapped[dict] = mapped_column(JSON)


class ModelPrediction(Base):
    __tablename__ = "model_predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("market_data_sessions.id"), index=True)
    symbol: Mapped[str] = mapped_column(String(16))
    ts_ms: Mapped[int] = mapped_column(BigInteger)
    version: Mapped[str] = mapped_column(String(100))
    schema_hash: Mapped[str | None] = mapped_column(String(64))
    prediction: Mapped[dict] = mapped_column(JSON)
    latency_ms: Mapped[float]
    fallback: Mapped[bool]
