from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import settings
from .engine.core import Engine
from .errors import ApiError
from .market.provider import provider
from .api import admin as admin_api, auth as auth_api, trader as trader_api, ws as ws_api

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("dealer")


def _err(request: Request, status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    rid = getattr(request.state, "request_id", "-")
    return JSONResponse({"error": {"code": code, "message": message, "request_id": rid}}, status_code=status,
                        headers=headers)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = provider()
    engine = Engine(store, hub=ws_api.hub)
    engine.bootstrap()
    engine.start()
    ws_api.hub.start(engine)
    app.state.engine = engine
    app.state.store = store
    log.info("dealer backend ready (run %s, speed %sx, synthetic=%s)", engine.es["run_id"], engine.es["speed"], store.synthetic)
    try:
        yield
    finally:
        await ws_api.hub.stop()
        await engine.stop()


def create_app() -> FastAPI:
    app = FastAPI(title="Quoteo dealer backend (SIMULATION - virtual money)", version="0.1.0", lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.engine = None
    app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
                       allow_headers=["Content-Type", "X-CSRF-Token", "Idempotency-Key"])

    @app.middleware("http")
    async def mw(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        try:
            resp = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("unhandled error")
            resp = _err(request, 500, "INTERNAL", "Internal error")
        resp.headers["X-Request-ID"] = request.state.request_id
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.exception_handler(ApiError)
    async def _api(request: Request, e: ApiError):
        return _err(request, e.status, e.code, e.message, e.headers)

    @app.exception_handler(RequestValidationError)
    async def _val(request: Request, e: RequestValidationError):
        msgs = "; ".join(f"{'.'.join(str(x) for x in err['loc'][1:])}: {err['msg']}" for err in e.errors()[:5])
        return _err(request, 422, "VALIDATION_ERROR", msgs or "invalid request")

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException):
        code = {404: "NOT_FOUND", 405: "VALIDATION_ERROR", 401: "UNAUTHENTICATED", 403: "FORBIDDEN"}.get(e.status_code, "INTERNAL")
        return _err(request, e.status_code, code, str(e.detail))

    from fastapi import APIRouter
    root = APIRouter(prefix="/api")
    root.include_router(auth_api.router)
    root.include_router(trader_api.router)
    root.include_router(admin_api.router)
    root.include_router(ws_api.router)

    @root.get("/healthz")
    def healthz():
        return {"ok": True}

    @root.get("/readyz")
    def readyz(request: Request):
        eng = request.app.state.engine
        if eng is None or not eng.ready or not eng.feed_ok() or not eng.ledger_status["ok"]:
            return JSONResponse({"ready": False}, status_code=503)
        return {"ready": True, "ledger_ok": eng.ledger_status.get("ok", True)}

    app.include_router(root)
    return app


app = create_app()
