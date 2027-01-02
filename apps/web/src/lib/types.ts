export type Side = 'BUY' | 'SELL'
export type OType = 'MARKET' | 'LIMIT'
export interface User { id: string; email: string; display_name: string; role: 'trader' | 'admin'; created_at_ms: number }
export interface Instrument { symbol: string; name: string; kind: 'crypto'; tick: string; lot: string; price_dp: number; qty_dp: number; max_order_qty: string; min_notional: string; status: 'open' | 'paused' | 'halted'; data_available?: boolean }
export interface Level { price: string; size: string }
export interface Quote { version: number; symbol: string; valid_until_ms: number; mid: string; bids: Level[]; asks: Level[]; mode: 'rule' | 'model' | 'fallback'; halted: boolean }
export interface Feed { mode: 'live' | 'replay' | 'demo'; status: string; healthy: boolean; synchronised: boolean; age_ms?: number; gaps: number; reconnects: number }
export interface Snapshot { market_ts_ms?: number; feed?: Feed; bids?: Level[]; asks?: Level[]; spread?: string; volatility_bp?: number; symbol: string; ltp: string; prev_close: string; change: string; change_pct: string; day_high: string; day_low: string; volume: string; quote: Quote; as_of_seq: number }
export interface Clock { feed?: Feed; market_ts_ms?: number; display_ts_ms: number; session_label: string; status: 'running' | 'paused' | 'halted' | 'closed'; speed: number; market_open: boolean; data_source?: string }
export interface Candle { t: number; o: number; h: number; l: number; c: number; v: number }
export interface MTrade { t_ms: number; price: string; qty: string; side: 'buy' | 'sell' }
export interface NewsItem { id: string; headline: string; source: string; published_ms: number; sentiment: { label: 'positive' | 'negative' | 'neutral'; score: string }; illustrative: true }
export interface PreviewReq { symbol: string; side: Side; type: OType; qty: string; limit_price?: string; tolerance_bp: number }
export interface Preview { quote_version: number; expires_at_ms: number; est_avg_price: string; est_notional: string; est_fee: string; funds_after: string; holdings_after: string; levels: { level: number; price: string; qty: string }[]; warnings: string[]; can_submit: boolean; blocking_reason?: string }
export type OStatus = 'open' | 'partly_filled' | 'filled' | 'cancelled' | 'rejected' | 'expired'
export interface Order { id: string; symbol: string; side: Side; type: OType; qty: string; limit_price: string | null; status: OStatus; filled_qty: string; avg_price: string | null; fee: string; reason_code: string | null; reason_text: string | null; fills: { level: number; qty: string; price: string; fee: string; fill_id?: string | number }[]; created_ms: number; updated_ms: number }
export interface OrderDetail { order: Order; timeline: { t_ms: number; event: string; detail: string }[] }
export interface Holding { symbol: string; qty: string; avg_price: string; last_price: string; value: string; pnl: string; pnl_pct: string; day_change: string }
export interface Holdings { realised_before_fees?: string; items: Holding[]; total_value: string; total_pnl: string }
export interface Funds { currency: 'VUSD'; cash: string; reserved: string; available: string; holdings_value: string; total_equity: string; starting_funds: string }
export interface StatementRow { t_ms: number; type: string; amount: string; balance_after: string; ref: string }
export interface TradeDetail { fill_id: string; order_id: string; symbol: string; side: 'buy' | 'sell' | 'BUY' | 'SELL'; qty: string; price: string; fee: string; t_ms: number; quote_seen: Quote; plain_text: string }
export interface Alert { id: string | number; severity: 'info' | 'warn' | 'warning' | 'critical'; title?: string; detail?: string; kind?: string; message?: string; t_ms: number; acked?: boolean }
export interface InvRow { symbol: string; qty: string; avg_cost: string; mark: string; value: string; limit_min: string; limit_max: string; unrealised?: string; utilisation_pct?: string }
export interface AdminOverview { net_profit: string; spread_earned: string; inventory_effect: string; fees: string; restock_cost: string; unexplained: string; equity: string; cash: string; inventory: InvRow[]; fills_today: number; volume_today: string; status: { feed?: Feed; quoter_mode: 'model' | 'rule'; model_version: string; kill_switch: boolean; replay_status: string; data_age_ms: number; fallback_count: number; data_source?: string; data_synthetic?: boolean; symbols_with_data?: string[] }; alerts: Alert[]; series: { t: number[]; net_profit: string[]; inventory: string[] } }
export interface AdminInventory { items: InvRow[]; series: { t_ms: number; qty: string; value: string }[]; restocks: { t_ms: number; kind: string; qty: string; price: string; fee: string; cost: string }[] }
export interface PnlRow { label: string; spread_earned: string; inventory_effect: string; fees: string; restock_cost: string; net: string }
export interface AdminPnl { rows: PnlRow[]; total: PnlRow & { unexplained?: string; ledger_net?: string }; drawdown_pct: string; series: { t_ms: number; net: string }[] }
export interface AdminCapital { cash: string; reserved: string; stock_value: string; equity: string; low_cash_alert_level: string; events: { id: string; t_ms: number; type: 'deposit' | 'withdraw'; amount: string; admin: string; reason: string }[] }
export type Limits = Record<string, any>
export interface AdminRisk { limits: Limits; usage: Record<string, any>; breaches: (string | { t_ms: number; limit: string; value: string; detail?: string })[]; meters: { data_age_ms: number; inference_ms: number; step_ms: number } }
export type SigSet = { up: string; flat: string; down: string }
export interface AdminLive { quote: Quote; raw_quote: Record<string, any>; adjustments: string[]; reference?: { best_bid?: string | null; best_ask?: string | null; mid?: string | null }; signals: Partial<Record<'10s' | '1m' | '2m' | '5m', SigSet>>; model: { mode: string | null; version: string | null; latency_ms: number | null; fallback_reason: string | null } }
export type NewsScope = 'market_wide' | 'matched' | 'none'
export interface NewsCfg { enabled: boolean; scope: NewsScope; source?: string; backend?: string }
export interface ModelRow { news?: NewsCfg; id: string; name: string; kind: string; created: string; metrics: Record<string, number | string>; active: boolean; path: string }
export interface LogRow { fill_id: string; t_ms: number; user: string; symbol: string; side: 'BUY' | 'SELL' | 'buy' | 'sell'; qty: string; price: string; spread_earned: string; pnl_1m: string | null; summary: string; flagged?: boolean }
export interface LogSection { kind: 'FACT' | 'RULE' | 'MODEL'; title: string; lines: string[]; taken?: { side: 'bid' | 'ask'; level: number; qty: string } }
export interface LogDetail { fill_id: string; headline: string; sections: LogSection[]; mark_outs: Record<string, string | null>; quote_version: number; model_version: string; balances: Record<string, string> }
export interface AdminUser { id: string | number; cash?: string | null; email: string; display_name: string; role: string; status?: string; disabled?: boolean; locked?: boolean; equity?: string; trades?: number; last_seen_ms?: number; created_at_ms?: number }
export interface AuditRow { id: string | number; t_ms: number; admin?: string; actor?: string; entity?: string; reason?: string; ip?: string; action: string; detail?: string; before?: unknown; after?: unknown }
export interface ApiErrorBody { error: { code: string; message: string; request_id?: string } }
