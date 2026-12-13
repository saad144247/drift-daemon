from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel

from drift_daemon.config import DriftDaemonConfig, load_config
from drift_daemon.engine import DriftDaemonEngine
from drift_daemon.models import (
    DaemonStatusResponse,
    DriftAlert,
    InferencePayload,
    IngestResponse,
    RoutingDecision,
)


class ForceFallbackRequest(BaseModel):
    enabled: bool


def create_app(config: DriftDaemonConfig | None = None) -> FastAPI:
    resolved_config = config or load_config()
    logging.basicConfig(
        level=getattr(logging, resolved_config.service.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = DriftDaemonEngine(config=resolved_config)
        app.state.engine = engine
        state, fallback_active, _ = await engine.circuit_breaker.get_state()
        engine.metrics.update_circuit_state(state, fallback_active)
        yield

    app = FastAPI(
        title="Automated MLOps & Live Feature Drift Alerting Daemon",
        version="1.0.0",
        lifespan=lifespan,
    )

    def _get_engine(request: Request) -> DriftDaemonEngine:
        engine: DriftDaemonEngine | None = getattr(request.app.state, "engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="Drift engine not initialized")
        return engine

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, str]:
        _get_engine(request)
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse, status_code=202)
    async def ingest(payload: InferencePayload, request: Request) -> IngestResponse:
        engine = _get_engine(request)
        return await engine.ingest_payload(payload)

    @app.post("/evaluate", response_model=DriftAlert | None)
    async def evaluate(request: Request) -> DriftAlert | None:
        engine = _get_engine(request)
        return await engine.evaluate_now()

    @app.get("/routing", response_model=RoutingDecision)
    async def routing(
        request: Request,
        request_id: str = Query(default="routing-check", min_length=1, max_length=128),
    ) -> RoutingDecision:
        engine = _get_engine(request)
        return await engine.get_routing_decision(request_id=request_id)

    @app.post("/routing/fallback", response_model=RoutingDecision)
    async def set_fallback(body: ForceFallbackRequest, request: Request) -> RoutingDecision:
        engine = _get_engine(request)
        return await engine.set_force_fallback(enabled=body.enabled)

    @app.get("/status", response_model=DaemonStatusResponse)
    async def status(request: Request) -> DaemonStatusResponse:
        engine = _get_engine(request)
        return await engine.get_status()

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        engine = _get_engine(request)
        payload_bytes, content_type = engine.metrics.render_latest()
        return Response(content=payload_bytes, media_type=content_type)

    return app


app = create_app()