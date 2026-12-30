from __future__ import annotations

STATUS = {
    "VALIDATION_ERROR": 422, "UNAUTHENTICATED": 401, "FORBIDDEN": 403, "CSRF_FAILED": 403, "NOT_FOUND": 404,
    "MARKET_HALTED": 409, "MARKET_PAUSED": 409, "KILL_SWITCH": 409, "MARKET_UNAVAILABLE": 409,
    "RATE_LIMITED": 429, "ACCOUNT_LOCKED": 423, "ORDER_NOT_CANCELLABLE": 409, "IDEMPOTENCY_MISMATCH": 409,
    "ENGINE_BUSY": 503, "INTERNAL": 500,
}


class ApiError(Exception):
    def __init__(self, code: str, message: str = "", status: int | None = None, headers: dict | None = None):
        super().__init__(message or code)
        self.code = code
        self.message = message or code.replace("_", " ").lower()
        self.status = status or STATUS.get(code, 400)
        self.headers = headers or {}
