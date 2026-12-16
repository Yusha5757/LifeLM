import json
import time
import uuid
import secrets
import asyncio
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Request, Response, HTTPException, Header, Depends, Query
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings

from .runtime.protocol import (
    RuntimeService, CancelToken, EventSink, ValidationResult,
    PaneRunRequest, PaneResult, RuntimeError_, ModelUnavailable, ModelLoadFailed,
    PoolBusy, GenerationFailed
)
from .api.fake_runtime import FakeRuntime
from .api.security import (
    IPHasher, RateLimiter, IdempotencyStore, constant_time_compare,
    generate_run_id, generate_run_secret
)
from .api.exposure import (
    load_config_exposure, load_public_limits,
    filter_config_for_exposure, apply_public_limits, sanitize_config_for_public, sanitize_error_for_public
)


class Settings(BaseSettings):
    LIFELM_MODE: str = "local"
    LIFELM_ENV: str = "dev"
    LIFELM_HOST: str = "127.0.0.1"
    LIFELM_PORT: int = 8000
    LIFELM_ENGINE: str = "real"
    LIFELM_MODEL_DIR: str = "./models"
    LIFELM_REGISTRY_PATH: str = "playground/registry/registry.json"
    LIFELM_REGISTRY_LOCK: str = "playground/registry/registry.lock.json"
    LIFELM_APPROVALS_PATH: str = "release/approvals.json"
    LIFELM_PUBLIC_LIMITS_PATH: str = "playground/contract/public_limits.json"
    LIFELM_EXPOSURE_PATH: str = "playground/contract/config_exposure.json"
    LIFELM_KNOWLEDGE_DIR: Optional[str] = None
    LIFELM_STATIC_DIR: str = "playground/web/dist"
    LIFELM_MAX_RESIDENT: int = 2
    LIFELM_MAX_ACTIVE: int = 1
    LIFELM_QUEUE_MAX: int = 8
    LIFELM_INTRA_THREADS: int = 2
    LIFELM_INTER_THREADS: int = 1
    LIFELM_ENABLE_INT8: int = 0
    LIFELM_ALLOWED_ORIGINS: str = ""
    LIFELM_TRUSTED_PROXY_CIDRS: str = "127.0.0.1/32,172.16.0.0/12"
    LIFELM_IP_HASH_SALT_FILE: str = "/srv/lifelm/ip_salt.bin"
    LIFELM_MAINTENANCE_FILE: str = "/srv/lifelm/MAINTENANCE"
    LIFELM_DAILY_RUN_CAP: int = 2000
    LIFELM_DAILY_EGRESS_MB: int = 3000
    LIFELM_STUCK_EXIT: int = 1
    LIFELM_LOG_LEVEL: str = "INFO"
    LIFELM_HF_REPO: str = ""
    HF_TOKEN: str = ""

    class Config:
        env_file = ".env"


settings = Settings()


# Global state
runtime: Optional[RuntimeService] = None
ip_hasher: Optional[IPHasher] = None
rate_limiter: Optional[RateLimiter] = None
idempotency_store: Optional[IdempotencyStore] = None
exposure_config: dict[str, Any] = {}
public_limits: dict[str, Any] = {}
daily_run_count = 0
daily_egress_bytes = 0
maintenance_mode = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime, ip_hasher, rate_limiter, idempotency_store, exposure_config, public_limits, maintenance_mode

    # Load config
    exposure_config = load_config_exposure(settings.LIFELM_EXPOSURE_PATH)
    public_limits = load_public_limits(settings.LIFELM_PUBLIC_LIMITS_PATH)

    # Initialize runtime
    if settings.LIFELM_ENGINE == "fake":
        runtime = FakeRuntime()
    else:
        # RealRuntime will be imported when needed
        from lifelm_server.runtime.runtime import RealRuntime
        runtime = RealRuntime(
            registry_path=settings.LIFELM_REGISTRY_PATH,
            schema_path="playground/registry/registry.schema.json",
            model_dir=settings.LIFELM_MODEL_DIR,
            max_resident=settings.LIFELM_MAX_RESIDENT,
            intra_threads=settings.LIFELM_INTRA_THREADS,
            inter_threads=settings.LIFELM_INTER_THREADS,
        )

    # Initialize security
    ip_hasher = IPHasher(settings.LIFELM_IP_HASH_SALT_FILE)
    rate_limiter = RateLimiter(
        ip_hasher=ip_hasher,
        active_limit=settings.LIFELM_MAX_ACTIVE,
        queued_limit=settings.LIFELM_QUEUE_MAX,
        runs_per_10min=settings.LIFELM_DAILY_RUN_CAP // 144,  # Approximate
        open_streams_limit=2,
    )
    idempotency_store = IdempotencyStore()

    # Check maintenance mode
    import os
    maintenance_mode = os.path.exists(settings.LIFELM_MAINTENANCE_FILE)

    # Check approvals for public mode
    if settings.LIFELM_MODE == "public":
        import os
        if not os.path.exists(settings.LIFELM_APPROVALS_PATH):
            raise RuntimeError("Public mode requires approvals.json")
        with open(settings.LIFELM_APPROVALS_PATH) as f:
            approvals = json.load(f)
        if not approvals.get("public_launch", {}).get("approved", False):
            raise RuntimeError("Public launch not approved")

    yield

    # Cleanup
    if runtime:
        runtime.close()


app = FastAPI(
    title="LifeLM Research Playground API",
    version="0.2.0",
    lifespan=lifespan,
)

# CORS
if settings.LIFELM_ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.LIFELM_ALLOWED_ORIGINS.split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# Security headers middleware
@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
    response.headers["X-LifeLM-Contract"] = "1.0.0"
    if settings.LIFELM_ENGINE == "fake":
        response.headers["X-LifeLM-Synthetic"] = "1"
    return response


# Request ID middleware
@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-Id", secrets.token_urlsafe(16))
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    return response


# Maintenance check
def check_maintenance():
    global maintenance_mode
    import os
    maintenance_mode = os.path.exists(settings.LIFELM_MAINTENANCE_FILE)
    if maintenance_mode:
        raise HTTPException(status_code=503, detail={"error": {"code": "maintenance", "message": "Service under maintenance", "details": [], "request_id": "maintenance", "retry_after_s": 60}})


# Rate limiting dependency
def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded and any(cidr.strip() for cidr in settings.LIFELM_TRUSTED_PROXY_CIDRS.split(",")):
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "127.0.0.1"


async def check_rate_limits(request: Request):
    check_maintenance()
    ip = get_client_ip(request)

    # Daily caps
    global daily_run_count, daily_egress_bytes
    if daily_run_count >= settings.LIFELM_DAILY_RUN_CAP:
        raise HTTPException(status_code=503, detail={"error": {"code": "daily_cap_reached", "message": "Daily run cap reached", "details": [], "request_id": request.state.request_id, "retry_after_s": 3600}})

    # Rate limiter checks
    if not rate_limiter.check_active(ip):
        raise HTTPException(status_code=429, detail={"error": {"code": "rate_limited", "message": "Per-IP active limit exceeded", "details": [], "request_id": request.state.request_id, "retry_after_s": 60}})

    if not rate_limiter.check_run_rate(ip):
        raise HTTPException(status_code=429, detail={"error": {"code": "rate_limited", "message": "Per-IP rate limit exceeded", "details": [], "request_id": request.state.request_id, "retry_after_s": 600}})


# Pydantic models for requests
class HistoryItem(BaseModel):
    role: str
    text: str
    provenance: Optional[str] = None
    tool_state: Optional[dict[str, str]] = None
    metadata: Optional[dict[str, Any]] = None


class PaneRequest(BaseModel):
    pane_id: str
    model_id: str
    preset: Optional[str] = None
    config: dict[str, Any] = Field(default_factory=dict)
    input: str
    history: list[HistoryItem] = Field(default_factory=list)


class RunRequest(BaseModel):
    contract_version: str = "1.0.0"
    client_request_id: Optional[str] = None
    mode: str
    panes: list[PaneRequest]


class ValidateRequest(BaseModel):
    model_id: str
    config: dict[str, Any]
    mode: str


class TokenizeRequest(BaseModel):
    model_id: str
    text: str


class PreviewPromptRequest(BaseModel):
    model_id: str
    config: dict[str, Any]
    history: list[HistoryItem] = Field(default_factory=list)
    user_input: str


# Helper functions
def get_runtime() -> RuntimeService:
    if runtime is None:
        raise HTTPException(status_code=503, detail={"error": {"code": "not_ready", "message": "Runtime not initialized", "details": [], "request_id": "init"}})
    return runtime


def validate_model_access(model_id: str) -> str:
    """Validate model exists and is available."""
    rt = get_runtime()
    catalog = rt.catalog()
    for model in catalog:
        if model["model_id"] == model_id or model.get("runtime_alias") == model_id:
            if model["status"] != "available":
                raise HTTPException(status_code=409, detail={"error": {"code": "model_unavailable", "message": f"Model not available: {model.get('status_reason')}", "details": [{"path": "model_id", "code": "model_unavailable", "message": model.get("status_reason")}], "request_id": "model"}})
            return model["model_id"]
    raise HTTPException(status_code=404, detail={"error": {"code": "unknown_model", "message": f"Unknown model: {model_id}", "details": [{"path": "model_id", "code": "unknown_model", "message": f"Unknown model: {model_id}"}], "request_id": "model"}})


# Endpoints
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    rt = get_runtime()
    health = rt.health()
    return {"ready": health.get("ok", False) and not maintenance_mode, "checks": health}


@app.get("/meta")
async def meta():
    rt = get_runtime()
    return {
        "contract_version": rt.contract_version,
        "app_version": "0.2.0-dev",
        "git_sha": "0000000",
        "mode": settings.LIFELM_MODE,
        "env": settings.LIFELM_ENV,
        "synthetic": settings.LIFELM_ENGINE == "fake",
        "maintenance": maintenance_mode,
        "features": {"compare": True, "diagnostics": True, "candidates": True, "answer_options": True, "int8": False, "local_experiments": settings.LIFELM_MODE == "local"},
        "limits": public_limits,
        "hardware_id": "oracle-a1-2ocpu-12gb",
        "release": {"public_launch_approved": False, "registry_version": rt.registry_version, "data_version": None},
        "disclaimer_version": 1,
        "server_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/models")
async def list_models():
    rt = get_runtime()
    return {"registry_version": rt.registry_version, "models": rt.catalog()}


@app.get("/models/{model_id}")
async def get_model(model_id: str):
    rt = get_runtime()
    catalog = rt.catalog()
    for model in catalog:
        if model["model_id"] == model_id:
            return model
    raise HTTPException(status_code=404, detail={"error": {"code": "unknown_model", "message": f"Unknown model: {model_id}", "details": [{"path": "model_id", "code": "unknown_model", "message": f"Unknown model: {model_id}"}], "request_id": "model"}})


@app.get("/config/schema")
async def config_schema():
    rt = get_runtime()
    schema = rt.config_schema()
    # Merge with exposure info
    for key, field_info in exposure_config.items():
        if key in schema:
            schema[key].update({k: v for k, v in field_info.items() if k not in ["class", "group", "label", "help"]})
    return {"parameters": schema}


@app.get("/config/defaults")
async def config_defaults():
    rt = get_runtime()
    defaults = rt.default_config()
    return sanitize_config_for_public(defaults, exposure_config)


@app.get("/presets")
async def presets():
    rt = get_runtime()
    presets = rt.presets()
    return {"presets": [{"preset_id": k, "label": k.replace("_", " ").title(), "description": "", **v} for k, v in presets.items()]}


@app.post("/config/validate")
async def config_validate(req: ValidateRequest):
    rt = get_runtime()
    canonical_id = validate_model_access(req.model_id)
    result = rt.validate(canonical_id, req.config, mode=req.mode)

    # Apply public limits
    if result.valid:
        _, errors = apply_public_limits(result.effective_config, public_limits)
        if errors:
            result.valid = False
            result.errors.extend(errors)

    # Sanitize for public
    if result.valid:
        result.effective_config = sanitize_config_for_public(result.effective_config, exposure_config)

    return {
        "valid": result.valid,
        "effective_config": result.effective_config,
        "changed_from_default": result.changed_from_default,
        "errors": result.errors,
        "warnings": result.warnings,
    }


@app.post("/prompt/preview")
async def prompt_preview(req: PreviewPromptRequest):
    rt = get_runtime()
    canonical_id = validate_model_access(req.model_id)
    history = [h.model_dump() for h in req.history]
    result = rt.preview_prompt(canonical_id, req.config, history, req.user_input)
    return result


@app.post("/tokenize")
async def tokenize(req: TokenizeRequest):
    rt = get_runtime()
    canonical_id = validate_model_access(req.model_id)
    tokens = rt.tokenize(canonical_id, req.text)
    return {"tokens": tokens}


@app.get("/queue")
async def queue_status():
    return {
        "queued": 0,  # Would be tracked by run manager
        "active": 0,
        "queue_max": public_limits.get("queue_max", 8),
        "active_max": public_limits.get("active_max", 1),
        "maintenance": maintenance_mode,
    }


# Run management (simplified - would use run manager)
run_store: dict[str, dict[str, Any]] = {}
run_events: dict[str, list[dict[str, Any]]] = {}


@app.post("/runs")
async def create_run(req: RunRequest, request: Request, x_client_retry_secret: Optional[str] = Header(None)):
    # Idempotency check
    if req.client_request_id and x_client_retry_secret:
        existing = idempotency_store.get(req.client_request_id, x_client_retry_secret)
        if existing:
            return existing

    # Validate mode and panes
    if req.mode == "single" and len(req.panes) != 1:
        raise HTTPException(status_code=422, detail={"error": {"code": "validation_failed", "message": "Single mode requires exactly one pane", "details": [], "request_id": request.state.request_id}})
    if req.mode == "compare" and len(req.panes) != 2:
        raise HTTPException(status_code=422, detail={"error": {"code": "validation_failed", "message": "Compare mode requires exactly two panes", "details": [], "request_id": request.state.request_id}})

    # Validate each pane
    ip = get_client_ip(request)
    if not rate_limiter.acquire_queued(ip):
        raise HTTPException(status_code=503, detail={"error": {"code": "queue_full", "message": "Queue full", "details": [], "request_id": request.state.request_id, "retry_after_s": 60}})

    run_id = generate_run_id()
    run_secret = generate_run_secret()

    effective = {}
    warnings = []
    for pane in req.panes:
        canonical_id = validate_model_access(pane.model_id)
        pane_dict = pane.model_dump()
        history = [h.model_dump() for h in pane_dict["history"]]
        result = rt.validate(canonical_id, pane_dict["config"], mode=req.mode)

        if not result.valid:
            rate_limiter.release_queued(ip)
            raise HTTPException(status_code=422, detail={"error": {"code": "validation_failed", "message": "Configuration validation failed", "details": result.errors, "request_id": request.state.request_id}})

        # Apply public limits
        _, errors = apply_public_limits(result.effective_config, public_limits)
        if errors:
            rate_limiter.release_queued(ip)
            raise HTTPException(status_code=422, detail={"error": {"code": "limit_exceeded", "message": "Public limit exceeded", "details": errors, "request_id": request.state.request_id}})

        effective[pane.pane_id] = {
            "model_id": canonical_id,
            "config": sanitize_config_for_public(result.effective_config, exposure_config),
            "changed_from_default": result.changed_from_default,
        }
        warnings.extend(result.warnings)

    # Store run
    run_store[run_id] = {
        "run_id": run_id,
        "run_secret": run_secret,
        "state": "queued",
        "queue_position": 0,
        "mode": req.mode,
        "panes": {p.pane_id: p.model_dump() for p in req.panes},
        "effective": effective,
        "created_at": time.time(),
        "client_ip": ip,
    }
    run_events[run_id] = []

    response = {
        "run_id": run_id,
        "run_secret": run_secret,
        "state": "queued",
        "queue_position": 0,
        "events_url": f"/v1/runs/{run_id}/events",
        "snapshot_url": f"/v1/runs/{run_id}",
        "execution": "sequential",
        "result_retention_after_terminal_s": 120,
        "effective": effective,
        "warnings": warnings,
    }

    # Idempotency store
    if req.client_request_id and x_client_retry_secret:
        idempotency_store.set(req.client_request_id, x_client_retry_secret, response)

    return JSONResponse(content=response, status_code=202, headers={"X-Request-Id": request.state.request_id})


@app.get("/runs/{run_id}")
async def get_run_snapshot(run_id: str, x_run_secret: str = Header(...)):
    run = run_store.get(run_id)
    if not run or not constant_time_compare(run["run_secret"], x_run_secret):
        raise HTTPException(status_code=404, detail={"error": {"code": "run_not_found", "message": "Run not found", "details": [], "request_id": "run"}})

    # Build snapshot from events
    panes = {}
    last_seq = 0
    for event in run_events.get(run_id, []):
        data = event.get("data", {})
        if event.get("event") == "pane.completed":
            panes[data["pane_id"]] = {
                "state": "completed",
                "final_text": data.get("final_text", ""),
                "stop_reason": data.get("stop_reason", ""),
                "counts": data.get("counts", {}),
                "metrics": data.get("metrics", {}),
            }
            last_seq = event.get("seq", 0)
        elif event.get("event") == "pane.error":
            panes[data["pane_id"]] = {
                "state": "error",
                "partial_text": data.get("partial_text", ""),
                "error": data.get("error", {}),
            }
            last_seq = event.get("seq", 0)

    return {
        "run_id": run_id,
        "state": run["state"],
        "created_ms_ago": int((time.time() - run["created_at"]) * 1000),
        "panes": panes,
        "last_seq": last_seq,
    }


# SSE endpoint
async def event_generator(run_id: str, run_secret: str, last_event_id: Optional[str] = None):
    run = run_store.get(run_id)
    if not run or not constant_time_compare(run["run_secret"], run_secret):
        yield f"event: error\ndata: {json.dumps({'error': {'code': 'run_not_found', 'message': 'Run not found'}})}\n\n"
        return

    events = run_events.get(run_id, [])
    start_idx = 0
    if last_event_id:
        try:
            target_seq = int(last_event_id)
            for i, e in enumerate(events):
                if e.get("seq", 0) > target_seq:
                    start_idx = i
                    break
        except ValueError:
            pass

    # Send missed events
    for event in events[start_idx:]:
        yield f"id: {event['seq']}\nevent: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"

    # Wait for new events
    while run_store.get(run_id, {}).get("state") not in ("completed", "failed", "cancelled"):
        await asyncio.sleep(0.1)
        new_events = run_events.get(run_id, [])
        for event in new_events[start_idx:]:
            yield f"id: {event['seq']}\nevent: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
        start_idx = len(new_events)

    # Send final event if not sent
    final_events = [e for e in run_events.get(run_id, []) if e.get("event") in ("run.completed", "run.error", "run.cancelled")]
    for event in final_events[start_idx:]:
        yield f"id: {event['seq']}\nevent: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"


@app.get("/runs/{run_id}/events")
async def run_events_sse(run_id: str, x_run_secret: str = Header(...), last_event_id: Optional[str] = Header(None, alias="Last-Event-ID")):
    return StreamingResponse(
        event_generator(run_id, x_run_secret, last_event_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/runs/{run_id}")
async def cancel_run(run_id: str, x_run_secret: str = Header(...)):
    run = run_store.get(run_id)
    if not run or not constant_time_compare(run["run_secret"], x_run_secret):
        raise HTTPException(status_code=404, detail={"error": {"code": "run_not_found", "message": "Run not found", "details": [], "request_id": "run"}})

    run["state"] = "cancelled"
    # Would cancel actual generation here

    return {"state": "cancelled"}


# Static file serving
@app.get("/")
async def serve_spa():
    static_dir = Path(settings.LIFELM_STATIC_DIR)
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "LifeLM Research Playground - SPA not built"}


@app.get("/{path:path}")
async def serve_static(path: str):
    static_dir = Path(settings.LIFELM_STATIC_DIR)
    file_path = static_dir / path
    if file_path.exists() and file_path.is_file():
        return FileResponse(file_path)
    # Fallback to SPA for client-side routing
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.LIFELM_HOST, port=settings.LIFELM_PORT)