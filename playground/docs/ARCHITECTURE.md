# Architecture Documentation

> Historical single-VM server design. The [current browser build](../../docs/inference.md#browser) uses a static frontend and ONNX Runtime Web. See [model architecture](../../docs/architecture.md) for the decoder.

## Overview

LifeLM Research Playground is a single-process, single-VM web application for interactive scientific exploration of the LifeLM language model.

## Components

### 1. Caddy (Reverse Proxy + TLS)
- Automatic HTTPS via ACME (Let's Encrypt)
- Reverse proxy to FastAPI with SSE support (`flush_interval -1`)
- Security headers (CSP, HSTS, X-Frame-Options, etc.)
- Body size limits on `/v1/*` (64 KB)
- Access logging without query strings or bodies

### 2. FastAPI Application (Single Process)
- **Port:** 8000 (internal)
- **Framework:** FastAPI + Pydantic v2
- **Runtime:** Single Python process with thread pool
- **Workers:** 1 (FastAPI) + thread pool for generation

#### Sub-components:
- **Rate Limiter**: Per-IP token buckets with HMAC-salted IP hashing
- **Run Manager**: In-memory run store, SSE streaming, cancellation
- **Model Pool**: LRU eviction, max 2 resident models, leases
- **RealRuntime**: Thin wrapper over LifeLM inference engine

### 3. LifeLM Inference Engine (Existing)
- **Model:** LifeLMGPT (99.6M params, 16 layers, 640 dim, 10 heads)
- **Architecture:** RoPE + RMSNorm + SwiGLU
- **Features:** KV cache, optimized inference, adaptive repetition
- **Tools:** Calculator (exact rational), Lookup (BM25)
- **Precision:** FP32 (INT8 dynamic quantization optional)

### 4. Model Storage
- **Format:** Safetensors (FP32, no pickle)
- **Mount:** Read-only `/srv/lifelm/models`
- **Registry:** JSON with SHA-256 verification
- **Max Resident:** 2 models (configurable)

### 5. Frontend (React + TypeScript + Vite)
- **Build:** ~51 KB gzipped
- **State:** Zustand stores
- **SSE:** EventSourcePolyfill with Last-Event-ID replay
- **Static Serving:** FastAPI `FileResponse` at `/`

---

## Data Flow

```
Client (Browser)
    │
    ▼
Caddy (TLS, Rate Limit, Security Headers)
    │
    ▼
FastAPI (Port 8000)
    │
    ├── /meta, /models, /config/* → Immediate response
    │
    └── POST /v1/runs
         │
         ▼
    Rate Limiter (per-IP token bucket)
         │
         ▼
    Run Manager (queue → active → streaming)
         │
         ▼
    Model Pool (acquire lease → load if cold → resident)
         │
         ▼
    RealRuntime.run_pane()
         │
         ├── Route input (native / calculator / lookup)
         │
         └── Generate (streaming via EventSink)
              │
              ▼
         SSE Events → Client
```

---

## Capacity Policy

### Why Single VM / One Process?

1. **Cost**: Oracle Always Free ARM VM (2 OCPU, 12 GB RAM) = $0/month
2. **Simplicity**: No Kubernetes, no service mesh, no message broker
3. **SSE**: Native streaming without Redis pub/sub
4. **Model Weights**: Single read-only mount shared across process
5. **State**: In-memory run store (ephemeral, ≤120s retention)
6. **Deployment**: Single `docker-compose up -d`

### Capacity Limits (Enforced)

| Resource | Limit | Rationale |
|----------|-------|-----------|
| Max Resident Models | 2 | ~2.5 GB each, fits in 9 GB container limit |
| Max Active Generations | 1 | Prevents CPU contention |
| Queue Depth | 8 | Bounded memory for run metadata |
| Per-IP Active | 1 | Fair sharing |
| Per-IP Queued | 1 | Prevents queue spam |
| Request Body | 64 KB | Prevents large payload attacks |
| Generation Deadline | 60s | Prevents stuck workers |

### Scaling (Not Supported)

- **Horizontal**: Not designed for multi-instance
- **Vertical**: Increase VM size if needed (not on Free tier)
- **Model Count**: Fixed at 17 evaluated checkpoints

---

## Security Architecture

### Defense in Depth

1. **Network**: Caddy terminates TLS, only port 8000 exposed internally
2. **Application**: Pydantic v2 strict validation, no pickle, body limits
3. **Rate Limiting**: HMAC-salted IP hashing, token buckets
4. **Secrets**: Run secrets (CSPRNG), constant-time compare, 60s TTL
5. **Headers**: CSP, HSTS, X-Frame-Options, X-Content-Type-Options
6. **Logging**: Structured JSON, salted IP only, no prompt/body logging
7. **CORS**: Closed by default, configurable origins
8. **Secrets Scanning**: Pre-commit + CI scan

### Data Protection

- **No prompt logging**: Prompts never written to disk
- **IP hashing**: Daily-rotated HMAC-SHA256, salt in `/srv/lifelm/ip_salt.bin`
- **Run secrets**: 192-bit CSPRNG, constant-time compare
- **Retention**: Run data deleted ≤120s after terminal event
- **No accounts**: No PII stored

---

## Deployment Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Oracle Cloud ARM VM                          │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  Docker Compose Stack                                      │ │
│  │  ┌─────────────┐  ┌─────────────────────────────────────┐ │ │
│  │  │   Caddy     │  │            App (FastAPI)            │ │ │
│  │  │  :80/:443   │──│  :8000 (internal)                   │ │ │
│  │  │  TLS, Proxy │  │  ┌───────────────────────────────┐  │ │ │
│  │  └─────────────┘  │  │ RealRuntime → LifeLMGPT        │  │ │ │
│  │                   │  │ Model Pool (max 2 resident)     │  │ │ │
│  │                   │  └───────────────────────────────┘  │ │ │
│  │                   └─────────────────────────────────────┘ │ │
│  │  Volumes:                                                 │ │
│  │  - /srv/lifelm/models → :ro /srv/lifelm/models           │ │
│  │  - /srv/lifelm/approvals.json → :ro /srv/lifelm/approvals.json │
│  │  - /srv/lifelm/ip_salt.bin → :ro /srv/lifelm/ip_salt.bin │ │
│  │  - /srv/lifelm/MAINTENANCE → :ro /srv/lifelm/MAINTENANCE │ │
│  │  - /srv/lifelm/logs → /var/log/caddy, /app/logs          │ │
│  │  - tmpfs: /tmp, /home/lifelm/.cache                       │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                 │
│  Systemd: lifelm-playground.service (auto-start)              │
│  Cron: reclaim check (5min), disk check (hourly)              │
│  Logrotate: daily, 14-day retention                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Failure Modes & Mitigations

| Failure | Detection | Mitigation |
|---------|-----------|------------|
| Model load failure | Pool state = `failed` | Cooldown (60s), fallback to next model |
| Generation timeout | 60s deadline | Worker killed, run marked `timeout` |
| OOM | Container restart | `mem_limit: 9g`, reduce `MAX_RESIDENT` |
| Stuck worker | 70s watchdog | `exit 70` → container restart |
| Oracle reclaim | Metadata check | Maintenance mode, graceful drain |
| Disk full | Cron check (hourly) | `docker system prune`, log rotation |
| TLS expiry | Caddy auto-renewal | Let's Encrypt 90-day certs |

---

## Monitoring & Observability

### Health Endpoints
- `GET /health` → `{"status":"ok"}`
- `GET /ready` → `{"ready": true, "checks": {...}}`
- `GET /meta` → Server metadata, limits, features

### Logs
- **App**: Structured JSON to stdout (Docker logs)
- **Caddy**: JSON access/error logs to `/var/log/caddy/`
- **System**: journald (docker, systemd)

### Metrics (Future)
- Prometheus `/metrics` endpoint
- Grafana dashboards
- Alerting on: error rate, latency p99, queue depth, memory