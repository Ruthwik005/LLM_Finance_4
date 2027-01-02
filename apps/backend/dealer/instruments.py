from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

D = Decimal


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    tick: Decimal
    lot: Decimal
    price_dp: int
    qty_dp: int
    max_order_qty: Decimal
    min_notional: Decimal
    base_size: Decimal      # total posted size per side
    start_mid: float        # synthetic data only
    sigma_bp: float         # synthetic per-step vol (bp)
    venue_symbol: str    # Bybit linear USDT perpetual symbol
    kind: str = "crypto"


INSTRUMENTS: dict[str, Instrument] = {
    "BTC": Instrument("BTC", "Bitcoin", D("0.01"), D("0.001"), 2, 3, D("2"), D("10"), D("1.0"), 27400.0, 0.6, "BTCUSDT"),
    "ETH": Instrument("ETH", "Ether", D("0.01"), D("0.01"), 2, 2, D("25"), D("10"), D("15"), 1850.0, 0.8, "ETHUSDT"),
    "SOL": Instrument("SOL", "Solana", D("0.001"), D("0.1"), 3, 1, D("2500"), D("10"), D("1600"), 16.5, 1.2, "SOLUSDT"),
}
SYMBOLS = list(INSTRUMENTS)
