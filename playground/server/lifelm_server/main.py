import json
import time
import uuid
import secrets
import asyncio
import threading
import hashlib
import math
import ipaddress
from pathlib import Path
from dataclasses import asdict
from typing import Literal
from pydantic import ConfigDict
from fastapi.exceptions import RequestValidationError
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
    LIFELM_IP_HASH_SALT_FILE: str = ".local-state/ip_salt.bin"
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
    global runtime, ip_hasher, rate_limiter, idempotency_store, exposure_config, public_limits, maintenance_mode, daily_run_count, daily_egress_bytes

    # This reference server is private/local until the complete public approval gate is implemented.
    if settings.LIFELM_MODE != "local":
        raise RuntimeError("Public reference-server mode is not release verified")
    daily_run_count = daily_egress_bytes = 0
    run_store.clear()
    run_events.clear()
    app.state.worker_tasks = set()
    app.state.retry_keys = {}
    app.state.generation_lock = asyncio.Lock()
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
    Path(settings.LIFELM_IP_HASH_SALT_FILE).parent.mkdir(parents=True, exist_ok=True)
    ip_hasher = IPHasher(settings.LIFELM_IP_HASH_SALT_FILE)
    rate_limiter = RateLimiter(
        ip_hasher=ip_hasher,
        active_limit=settings.LIFELM_MAX_ACTIVE,
        queued_limit=public_limits.get("per_ip_queued", 1),
        runs_per_10min=public_limits.get("per_ip_runs_per_10min", 20),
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

    try:
        yield
    finally:
        for run in run_store.values():
            run["cancel"].set()
        if app.state.worker_tasks:
            await asyncio.gather(*list(app.state.worker_tasks), return_exceptions=True)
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
    request_id = secrets.token_urlsafe(16)
    request.state.request_id = request_id
    if request.method == "POST" and request.url.path.startswith("/v1/"):
        # Bound streamed bytes even if Content-Length is absent or false.
        chunks = bytearray()
        async for chunk in request.stream():
            chunks.extend(chunk)
            if len(chunks) > 65536:
                return JSONResponse({"error":{"code":"limit_exceeded","message":"Request too large","details":[],"request_id":request_id}}, status_code=413, headers={"X-Request-Id":request_id,"X-LifeLM-Contract":"1.0.0"})
        def pairs(items):
            obj = {}
            for key,value in items:
                if key in obj: raise ValueError("Duplicate key")
                obj[key] = value
            return obj
        def bad_constant(value): raise ValueError("Nonfinite JSON")
        def check_depth(value, depth=0):
            if depth > 16: raise ValueError("Excessive nesting")
            if isinstance(value, dict):
                for item in value.values(): check_depth(item, depth+1)
            elif isinstance(value, list):
                for item in value: check_depth(item, depth+1)
            elif isinstance(value,float) and not math.isfinite(value): raise ValueError("Nonfinite JSON")
        try:
            check_depth(json.loads(chunks, object_pairs_hook=pairs, parse_constant=bad_constant))
        except (ValueError, RecursionError, UnicodeError):
            return JSONResponse({"error":{"code":"validation_failed","message":"Invalid JSON","details":[],"request_id":request_id}},status_code=422,headers={"X-Request-Id":request_id,"X-LifeLM-Contract":"1.0.0"})
        request._body = bytes(chunks)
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
    # Direct loopback profile: never trust arbitrary forwarded headers.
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
class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class HistoryItem(StrictRequest):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=2000)
    provenance: Optional[Literal["native", "calculator", "lookup", "forced", "mixed"]] = None
    tool_state: Optional[dict[str, str]] = None


class PaneRequest(StrictRequest):
    pane_id: Literal["a", "b"]
    model_id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    preset: Optional[str] = None
    config: dict[str, Any] = Field(default_factory=dict)
    input: str = Field(min_length=1, max_length=2000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=6)


class RunRequest(StrictRequest):
    contract_version: Literal["1.0.0"]
    client_request_id: Optional[str] = Field(default=None, max_length=64)
    mode: Literal["single", "compare"]
    panes: list[PaneRequest] = Field(min_length=1, max_length=2)


class ValidateRequest(StrictRequest):
    model_id: str
    config: dict[str, Any]
    mode: Literal["single", "compare"]


class TokenizeRequest(StrictRequest):
    model_id: str
    text: str = Field(max_length=2000)


class PreviewPromptRequest(StrictRequest):
    model_id: str
    config: dict[str, Any]
    history: list[HistoryItem] = Field(default_factory=list, max_length=6)
    user_input: str = Field(max_length=2000)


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
@app.get("/v1/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/ready")
async def ready():
    rt = get_runtime()
    health = rt.health()
    ok = health.get("ok", False) and not maintenance_mode
    return JSONResponse({"ready": ok, "checks": health},status_code=200 if ok else 503)


@app.get("/v1/meta")
async def meta():
    rt = get_runtime()
    return {
        "contract_version": rt.contract_version,
        "app_version": "0.2.0-dev",
        "git_sha": None,
        "mode": settings.LIFELM_MODE,
        "env": settings.LIFELM_ENV,
        "synthetic": settings.LIFELM_ENGINE == "fake",
        "maintenance": maintenance_mode,
        "features": {"compare": True, "diagnostics": True, "candidates": True, "answer_options": True, "int8": False, "local_experiments": settings.LIFELM_MODE == "local"},
        "limits": public_limits,
        "hardware_id": "local-unmeasured",
        "release": {"public_launch_approved": False, "registry_version": rt.registry_version, "data_version": None},
        "disclaimer_version": 1,
        "server_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/v1/models")
async def list_models():
    rt = get_runtime()
    return {"registry_version": rt.registry_version, "models": rt.catalog()}


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    rt = get_runtime()
    catalog = rt.catalog()
    for model in catalog:
        if model["model_id"] == model_id:
            return model
    raise HTTPException(status_code=404, detail={"error": {"code": "unknown_model", "message": f"Unknown model: {model_id}", "details": [{"path": "model_id", "code": "unknown_model", "message": f"Unknown model: {model_id}"}], "request_id": "model"}})


@app.get("/v1/config/schema")
async def config_schema():
    rt = get_runtime()
    schema = rt.config_schema()
    # Merge with exposure info
    for key, field_info in exposure_config.items():
        if key in schema:
            schema[key].update(field_info)
    return {"parameters": {k: v for k, v in schema.items() if exposure_config.get(k, {}).get("class") in {"basic", "advanced", "experimental", "display_only"}}}


@app.get("/v1/config/defaults")
async def config_defaults():
    rt = get_runtime()
    defaults = rt.default_config()
    return sanitize_config_for_public(defaults, exposure_config)


@app.get("/v1/presets")
async def presets():
    rt = get_runtime()
    presets = rt.presets()
    return {"presets": [{"preset_id": k, "label": k.replace("_", " ").title(), "description": "", "overrides": sanitize_config_for_public(v["overrides"], exposure_config), "resolved": sanitize_config_for_public(v["resolved"], exposure_config)} for k, v in presets.items()]}


@app.post("/v1/config/validate")
async def config_validate(req: ValidateRequest):
    rt = get_runtime()
    canonical_id = validate_model_access(req.model_id)
    if any(exposure_config.get(k, {}).get("class") not in {"basic", "advanced", "experimental"} for k in req.config):
        return {"valid":False,"effective_config":{},"changed_from_default":[],"errors":[{"path":"config","code":"field_not_permitted","message":"Non-editable or unknown field"}],"warnings":[]}
    result = rt.validate(canonical_id, req.config, mode=req.mode)

    # Apply public limits
    if result.valid:
        _, errors = apply_public_limits(result.effective_config, public_limits)
        if errors:
            result.valid = False
            result.errors.extend(errors)

    # Sanitize for public
    result.effective_config = sanitize_config_for_public(result.effective_config, exposure_config) if result.valid else {}
    result.changed_from_default = [k for k in result.changed_from_default if k in result.effective_config]

    return {
        "valid": result.valid,
        "effective_config": result.effective_config,
        "changed_from_default": result.changed_from_default,
        "errors": result.errors,
        "warnings": result.warnings,
    }


@app.post("/v1/prompt/preview")
async def prompt_preview(req: PreviewPromptRequest):
    rt = get_runtime()
    canonical_id = validate_model_access(req.model_id)
    history = [h.model_dump() for h in req.history]
    validated = validate_overrides(rt, canonical_id, req.config, "single")
    result = rt.preview_prompt(canonical_id, validated.effective_config, history, req.user_input)
    return result


@app.post("/v1/tokenize")
async def tokenize(req: TokenizeRequest):
    rt = get_runtime()
    canonical_id = validate_model_access(req.model_id)
    tokens = rt.tokenize(canonical_id, req.text)
    return {"tokens": tokens}


@app.get("/v1/queue")
async def queue_status():
    return {
        "queued": sum(r["state"] == "queued" for r in run_store.values()),
        "active": sum(r["state"] == "running" for r in run_store.values()),
        "queue_max": public_limits.get("queue_max", 8),
        "active_max": public_limits.get("active_max", 1),
        "maintenance": maintenance_mode,
    }


# Local reference run manager: event-loop-owned state, one worker at a time.
run_store: dict[str, dict[str, Any]] = {}
run_events: dict[str, list[dict[str, Any]]] = {}
TERMINAL = {"completed", "failed", "cancelled"}


def fail(status, code, message, details=None):
    raise HTTPException(status, detail={"error": {"code": code, "message": message, "details": details or []}})


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    detail = exc.detail
    error = detail.get("error", {}) if isinstance(detail, dict) else {"code": "http_error", "message": str(detail), "details": []}
    error["request_id"] = request.state.request_id
    return JSONResponse({"error": error}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def request_error(request, exc):
    details = [{"path": ".".join(map(str, e["loc"])), "code": e["type"], "message": e["msg"]} for e in exc.errors()]
    return JSONResponse({"error": {"code": "validation_failed", "message": "Invalid request", "details": details, "request_id": request.state.request_id}}, status_code=422)


def owned(run_id, secret):
    prune_runs()
    run = run_store.get(run_id)
    if not run or not constant_time_compare(run["run_secret"], secret or ""):
        fail(404, "run_not_found", "Run not found")
    return run


def prune_runs():
    now = time.monotonic()
    for key, run in list(run_store.items()):
        if run.get("terminal_at", now) + 120 < now:
            run_store.pop(key, None)
            run_events.pop(key, None)
    if idempotency_store:
        idempotency_store.cleanup()
    app.state.retry_keys = {k:v for k,v in app.state.retry_keys.items() if v[0]>now}


def emit(run, event, **fields):
    run["seq"] += 1
    data = {**fields, "run_id": run["run_id"], "seq": run["seq"], "t_ms": int((time.monotonic()-run["started_at"])*1000)}
    events = run_events[run["run_id"]]
    events.append({"seq": run["seq"], "event": event, "data": data})
    if len(events) > public_limits.get("event_ring_max", 5000):
        del events[0]
    pane = run["panes"].get(data.get("pane_id"))
    if pane is not None:
        if event == "pane.started": pane["state"] = "running"
        elif event == "pane.delta":
            pane["partial_text"] = pane.get("partial_text", "")[:data["replace_from"]] + data["text"]
        elif event == "pane.completed": pane.update(state="completed", **{k: data[k] for k in ("final_text", "stop_reason", "counts", "metrics", "provenance")})
        elif event == "pane.error": pane.update(state="error", error=data["error"])
        elif event == "pane.cancelled": pane["state"] = "cancelled"


class Sink:
    def __init__(self, loop, run, pane_id):
        self.loop, self.run, self.pane_id = loop, run, pane_id
        self.index = 0
        self.tokens = 0
    def send(self, name, **data):
        data["pane_id"] = self.pane_id
        self.loop.call_soon_threadsafe(lambda: emit(self.run, "pane." + name, **data))
    def phase(self, name): self.send("phase", phase=name)
    def prompt(self, info): self.send("prompt", **info)
    def route(self, info): self.send("route", **info)
    def tool_result(self, info): self.send("tool_result", **info)
    def diagnostic(self, step): self.send("diagnostic", **step)
    def delta(self, text, token_ids, provenance, *, replace_from):
        self.tokens += len(token_ids or [])
        self.send("delta", text=text, replace_from=replace_from, text_offset=replace_from, token_count=self.tokens, provenance=provenance, delta_index=self.index, **({"token_ids": token_ids} if token_ids is not None else {}))
        self.index += 1


async def execute_run(run, requests):
    ip = run["client_ip"]
    active = False
    queued = True
    try:
        async with app.state.generation_lock:
            rate_limiter.release_queued(ip)
            queued = False
            if run["cancel"].is_set(): return
            if time.monotonic() - run["started_at"] > public_limits.get("queue_wait_max_s", 120):
                run["state"] = "failed"
                emit(run, "run.error", error={"code": "queue_timeout", "message": "Queue wait expired"})
                return
            active = rate_limiter.acquire_active(ip)
            if not active: raise RuntimeError("Active slot unavailable")
            run["state"] = "running"
            run["queue_ms"] = int((time.monotonic()-run["started_at"])*1000)
            emit(run, "run.started", queue_ms=run["queue_ms"])
            for req in requests:
                if run["cancel"].is_set(): break
                emit(run, "pane.started", pane_id=req.pane_id, model_id=req.model_id)
                sink = Sink(asyncio.get_running_loop(), run, req.pane_id)
                try:
                    result = await asyncio.to_thread(get_runtime().run_pane, req, sink, run["cancel"])
                    fields = asdict(result)
                    fields["metrics"]["queue_ms"] = run["queue_ms"]
                    fields["effective_config_hash"] = "sha256:" + hashlib.sha256(json.dumps(run["effective"][req.pane_id]["config"], sort_keys=True).encode()).hexdigest()
                    fields["replay"] = {"contract_version": "1.0.0", "model_id": req.model_id, "config": run["effective"][req.pane_id]["config"], "history": req.history, "input": req.user_input, "preset": None}
                    if run["cancel"].is_set() or result.stop_reason == "cancelled":
                        emit(run,"pane.cancelled",pane_id=req.pane_id,partial_text=result.final_text,counts=result.counts,metrics=result.metrics)
                    else:
                        emit(run, "pane.completed", pane_id=req.pane_id, model_id=req.model_id, **fields)
                except Exception:
                    emit(run, "pane.error", pane_id=req.pane_id, error={"code": "generation_failed", "message": "Generation failed"}, partial_text=run["panes"][req.pane_id].get("partial_text", ""))
    except Exception:
        run["state"] = "failed"
        emit(run, "run.error", error={"code": "internal", "message": "Run failed"})
    finally:
        if queued: rate_limiter.release_queued(ip)
        if active: rate_limiter.release_active(ip)
        if run["cancel"].is_set():
            for pid, pane in run["panes"].items():
                if pane["state"] in {"pending", "running"}: emit(run, "pane.cancelled", pane_id=pid, partial_text=pane.get("partial_text", ""))
            run["state"] = "cancelled"
            emit(run, "run.cancelled", cancelled_by="client", pane_outcomes={k: p["state"] for k,p in run["panes"].items()})
        elif run["state"] != "failed":
            run["state"] = "completed"
            emit(run, "run.completed" if run["state"] == "completed" else "run.error", pane_outcomes={k:p["state"] for k,p in run["panes"].items()}, total_ms=int((time.monotonic()-run["started_at"])*1000))
        run["terminal_at"] = time.monotonic()


def validate_overrides(rt, model_id, config, mode, preset=None):
    if any(exposure_config.get(k, {}).get("class") not in {"basic", "advanced", "experimental"} for k in config):
        fail(422, "field_not_permitted", "Unknown or non-editable configuration field")
    merged = {}
    if preset:
        available = rt.presets()
        if preset not in available: fail(422, "unknown_preset", "Unknown preset")
        merged.update(available[preset]["overrides"])
    merged.update(config)
    result = rt.validate(model_id, merged, mode=mode)
    if not result.valid: fail(422, "validation_failed", "Configuration validation failed", result.errors)
    _, errors = apply_public_limits(result.effective_config, public_limits)
    if errors: fail(422, "limit_exceeded", "Configuration limit exceeded", errors)
    return result


@app.post("/v1/runs")
async def create_run(req: RunRequest, request: Request, x_client_retry_secret: Optional[str] = Header(None)):
    global daily_run_count
    prune_runs()
    check_maintenance()
    if req.client_request_id:
        try: uuid.UUID(req.client_request_id)
        except ValueError: fail(422,"validation_failed","Invalid retry ID")
        if not x_client_retry_secret or not 22 <= len(x_client_retry_secret) <= 128:
            fail(422,"validation_failed","Retry secret required")
        key = req.client_request_id
        digest = hashlib.sha256(x_client_retry_secret.encode()).hexdigest()
        payload = hashlib.sha256(json.dumps(req.model_dump(),sort_keys=True).encode()).hexdigest()
        previous = app.state.retry_keys.get(key)
        if previous and previous[0] > time.monotonic():
            if previous[1] != digest or previous[2] != payload: fail(409,"idempotency_conflict","Retry conflict")
            return JSONResponse(previous[3],status_code=202)
    if [p.pane_id for p in req.panes] != (["a"] if req.mode == "single" else ["a", "b"]):
        fail(422, "validation_failed", "Invalid pane layout")
    rt = get_runtime()
    effective, requests, warnings = {}, [], []
    work = 0
    run_id, secret = generate_run_id(), generate_run_secret()
    for pane in req.panes:
        if len(pane.history)%2 or any(h.role != ("user" if i%2==0 else "assistant") for i,h in enumerate(pane.history)):
            fail(422, "validation_failed", "History must contain alternating complete turns")
        if any(len(v)>200 for h in pane.history for v in (h.tool_state or {}).values()):
            fail(422, "validation_failed", "Tool state too large")
        if not pane.input.strip() or sum(len(h.text) for h in pane.history) > 4000:
            fail(422, "validation_failed", "Empty input or history too large")
        model_id = validate_model_access(pane.model_id)
        result = validate_overrides(rt, model_id, pane.config, req.mode, pane.preset)
        c = result.effective_config
        work += c.get("max_new_tokens", 96)*max(c.get("candidate_count", 1), 1 + int(c.get("quality_retry", False)))
        effective[pane.pane_id] = {"model_id": model_id, "config": sanitize_config_for_public(c, exposure_config), "changed_from_default": [k for k in result.changed_from_default if k in sanitize_config_for_public(c, exposure_config)]}
        requests.append(PaneRunRequest(pane.pane_id, model_id, c, [h.model_dump(exclude_none=True) for h in pane.history], pane.input, run_id))
        warnings.extend(result.warnings)
    if work > public_limits.get("work_tokens_per_run", 320): fail(422, "limit_exceeded", "Combined work limit exceeded")
    await check_rate_limits(request)
    ip = get_client_ip(request)
    if sum(r["state"] == "queued" for r in run_store.values()) >= public_limits.get("queue_max", 8) or not rate_limiter.acquire_queued(ip):
        fail(503, "queue_full", "Queue full")
    daily_run_count += 1
    run = {"run_id": run_id, "run_secret": secret, "state": "queued", "mode": req.mode, "effective": effective, "started_at": time.monotonic(), "seq": 0, "cancel": threading.Event(), "client_ip": ip, "panes": {p.pane_id: {"state": "pending", "partial_text": ""} for p in req.panes}}
    run_store[run_id], run_events[run_id] = run, []
    response = {"run_id": run_id, "run_secret": secret, "state": "queued", "queue_position": sum(r["state"] == "queued" for r in run_store.values())-1, "events_url": f"/v1/runs/{run_id}/events", "snapshot_url": f"/v1/runs/{run_id}", "execution": "sequential", "result_retention_after_terminal_s": 120, "effective": effective, "warnings": warnings}
    emit(run, "run.accepted", contract_version="1.0.0", mode=req.mode, execution="sequential", effective=effective, queue_position=response["queue_position"], synthetic=settings.LIFELM_ENGINE == "fake")
    if req.client_request_id:
        app.state.retry_keys[key] = (time.monotonic()+60, digest, payload, response)
    task = asyncio.create_task(execute_run(run, requests))
    app.state.worker_tasks.add(task)
    task.add_done_callback(app.state.worker_tasks.discard)
    return JSONResponse(response, status_code=202)


@app.get("/v1/runs/{run_id}")
async def get_run_snapshot(run_id: str, x_run_secret: Optional[str] = Header(None)):
    run = owned(run_id, x_run_secret)
    return {"run_id": run_id, "state": run["state"], "created_ms_ago": int((time.monotonic()-run["started_at"])*1000), "panes": run["panes"], "last_seq": run["seq"]}


@app.get("/v1/runs/{run_id}/events")
async def run_events_sse(run_id: str, request: Request, x_run_secret: Optional[str] = Header(None), last_event_id: Optional[str] = Header(None, alias="Last-Event-ID")):
    run = owned(run_id, x_run_secret)
    try: cursor = int(last_event_id or 0)
    except ValueError: fail(422, "invalid_cursor", "Invalid event cursor")
    events = run_events[run_id]
    if cursor < 0 or cursor > run["seq"]: fail(409, "event_cursor_invalid", "Invalid event cursor")
    if events and cursor < events[0]["seq"]-1: fail(409, "event_cursor_invalid", "Event cursor expired; retrieve snapshot")
    ip = get_client_ip(request)
    if not rate_limiter.acquire_stream(ip): fail(429, "rate_limited", "Too many streams")
    async def stream():
        nonlocal cursor
        last = time.monotonic()
        try:
            while True:
                for e in list(events):
                    if e["seq"] > cursor:
                        cursor = e["seq"]
                        yield f"id: {cursor}\nevent: {e['event']}\ndata: {json.dumps(e['data'], ensure_ascii=False)}\n\n"
                        last = time.monotonic()
                if run["state"] in TERMINAL and cursor == run["seq"]: break
                if time.monotonic()-last >= 10:
                    yield ": heartbeat\n\n"
                    last = time.monotonic()
                await asyncio.sleep(.05)
        finally: rate_limiter.release_stream(ip)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.delete("/v1/runs/{run_id}")
async def cancel_run(run_id: str, x_run_secret: Optional[str] = Header(None)):
    run = owned(run_id, x_run_secret)
    if run["state"] not in TERMINAL: run["cancel"].set()
    return {"state": run["state"], "cancel_requested": run["cancel"].is_set()}


@app.get("/v1/resident")
async def resident():
    return {"models": get_runtime().resident()}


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
    if path == "v1" or path.startswith("v1/"):
        fail(404, "not_found", "Unknown API route")
    file_path = (static_dir / path).resolve()
    if not file_path.is_relative_to(static_dir.resolve()):
        fail(404, "not_found", "Not found")
    if path.startswith("assets/") and file_path.exists() and file_path.is_file():
        return FileResponse(file_path)
    # Fallback to SPA for client-side routing
    index_file = static_dir / "index.html"
    if index_file.exists() and (path in {"playground", "compare", "models", "about", "research"} or path.startswith("research/")):
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.LIFELM_HOST, port=settings.LIFELM_PORT)