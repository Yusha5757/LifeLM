# API Documentation

> Historical FastAPI contract. The [live browser application](https://lifelm.vercel.app/playground) runs inference in a client worker. See the [current browser guide](../../docs/inference.md#browser).

**Contract Version:** 1.0.0
**Base URL:** `https://api.lifelm.example.com/v1`

## Authentication

No authentication required. Rate limiting via salted-hash IP.

## Headers

| Header | Required | Description |
|--------|----------|-------------|
| `Content-Type` | Yes | `application/json` |
| `X-Request-Id` | No | Client request ID (UUID) |
| `X-Client-Retry-Secret` | For idempotency | 192-bit secret for retry |
| `X-Run-Secret` | For run operations | 192-bit secret from `/runs` response |
| `Last-Event-ID` | For SSE replay | Sequence number from previous event |

## Endpoints

### Health & Readiness

#### GET `/health`
```json
{
  "status": "ok"
}
```

#### GET `/ready`
```json
{
  "ready": true,
  "checks": {
    "ok": true,
    "degraded": false,
    "detail": {
      "resident_models": 1,
      "max_resident": 2
    }
  }
}
```

### Metadata

#### GET `/meta`
```json
{
  "contract_version": "1.0.0",
  "app_version": "0.2.0",
  "git_sha": "abc123",
  "mode": "public",
  "env": "prod",
  "synthetic": false,
  "maintenance": false,
  "features": {
    "compare": true,
    "diagnostics": true,
    "candidates": true,
    "answer_options": true,
    "int8": false,
    "local_experiments": false
  },
  "limits": {...},
  "hardware_id": "oracle-a1-2ocpu-12gb",
  "release": {
    "public_launch_approved": true,
    "registry_version": "1.0.0",
    "data_version": "2026-12-17.1"
  },
  "disclaimer_version": 1,
  "server_time": "2026-12-17T12:00:00Z"
}
```

### Models

#### GET `/models`
```json
{
  "registry_version": "1.0.0",
  "models": [
    {
      "model_id": "final",
      "display_name": "FCL-03 Final (default)",
      "family": "lifelm-v02-transformer",
      "stage": "post_training",
      "description": "Selected default checkpoint.",
      "parameter_count": 99631744,
      "tokenizer_id": "bpe16k_fcl05",
      "context_ceiling": 2048,
      "precision": "fp32",
      "artifact_sha256": "abc123...",
      "registry_version": "1.0.0",
      "status": "available",
      "status_reason": null,
      "runtime_state": "cold",
      "is_default": true,
      "capabilities": {...},
      "disabled_fields": {},
      "research": {...}
    }
  ]
}
```

#### GET `/models/{model_id}`
Returns single model catalog entry.

### Configuration

#### GET `/config/schema`
Returns full parameter schema with exposure metadata.

#### GET `/config/defaults`
Returns locked production defaults (public projection only).

#### GET `/presets`
```json
{
  "presets": [
    {
      "preset_id": "default_optimized",
      "label": "Default Optimized",
      "description": "Production default with optimizations",
      "overrides": {},
      "resolved": {...},
      "differs_from_default": [],
      "guard_enabled": true
    }
  ]
}
```

#### POST `/config/validate`
**Request:**
```json
{
  "model_id": "final",
  "config": {"temperature": 0.7, "top_p": 0.9},
  "mode": "single"
}
```

**Response (valid):**
```json
{
  "valid": true,
  "effective_config": {...},
  "changed_from_default": ["temperature", "top_p"],
  "errors": [],
  "warnings": []
}
```

**Response (invalid):**
```json
{
  "valid": false,
  "effective_config": {...},
  "changed_from_default": [],
  "errors": [
    {"path": "temperature", "code": "out_of_range", "message": "must be ≤ 2.0", "limit": 2.0, "value": 3.5}
  ],
  "warnings": [{"code": "deprecated_alias", "message": "'fcl03_final' is a legacy alias; use 'final'"}]
}
```

### Prompt & Tokenizer

#### POST `/prompt/preview`
```json
{
  "model_id": "final",
  "config": {"temperature": 0.0},
  "history": [],
  "user_input": "What is a gradient?"
}
```

**Response:**
```json
{
  "prompt_text": "User: What is a gradient?\nAssistant:",
  "prompt_tokens": 14,
  "effective_context": 2048,
  "output_reservation": 96,
  "history_tokens_used": 0,
  "history_turns_dropped": 0,
  "truncated": false
}
```

#### POST `/tokenize`
```json
{
  "model_id": "final",
  "text": "Hello world"
}
```

**Response:**
```json
{
  "tokens": [
    {"id": 15496, "text": "Hello", "start": 0, "end": 5},
    {"id": 995, "text": " world", "start": 5, "end": 11}
  ]
}
```

### Queue

#### GET `/queue`
```json
{
  "queued": 0,
  "active": 1,
  "queue_max": 8,
  "active_max": 1,
  "maintenance": false
}
```

### Runs

#### POST `/runs`
**Request:**
```json
{
  "contract_version": "1.0.0",
  "client_request_id": "uuid",
  "mode": "single",
  "panes": [{
    "pane_id": "a",
    "model_id": "final",
    "preset": "default_optimized",
    "config": {},
    "input": "What is a gradient?",
    "history": []
  }]
}
```

**Headers:**
- `X-Client-Retry-Secret`: 192-bit secret (for idempotency)

**Response (202 Accepted):**
```json
{
  "run_id": "run_Qk3ZL8n0u2p9XeYbT1mC7A",
  "run_secret": "rs_0f9uS4b2LhC7yP3dQmXz8WJv1Ea6TnKo",
  "state": "queued",
  "queue_position": 0,
  "events_url": "/v1/runs/run_Qk3ZL8n0u2p9XeYbT1mC7A/events",
  "snapshot_url": "/v1/runs/run_Qk3ZL8n0u2p9XeYbT1mC7A",
  "execution": "sequential",
  "result_retention_after_terminal_s": 120,
  "effective": {
    "a": {"model_id": "final", "config": {...}, "changed_from_default": []}
  },
  "warnings": []
}
```

#### GET `/runs/{run_id}`
**Header:** `X-Run-Secret: <secret>`

**Response:**
```json
{
  "run_id": "run_Qk3ZL8n0u2p9XeYbT1mC7A",
  "state": "completed",
  "created_ms_ago": 2160,
  "panes": {
    "a": {
      "state": "completed",
      "final_text": "A gradient is a vector...",
      "stop_reason": "eos",
      "counts": {"prompt_tokens": 14, "generated_tokens": 23, "context_used": 37, "context_limit": 2048},
      "metrics": {"queue_ms": 0, "load_ms": null, "prefill_ms": 100, "decode_ms": 2000, "total_ms": 2150, "prefill_tokens_per_s": 140.0, "decode_tokens_per_s": 11.5}
    }
  },
  "last_seq": 9
}
```

#### GET `/runs/{run_id}/events`
**Headers:**
- `X-Run-Secret: <secret>`
- `Last-Event-ID`: optional, sequence number

**Response:** Server-Sent Events stream

**Event Format:**
```
id: 1
event: run.accepted
data: {"run_id": "...", "seq": 1, "t_ms": 3, ...}

id: 2
event: pane.delta
data: {"pane_id": "a", "delta_index": 0, "text": " A", "text_offset": 0, "token_count": 1, "provenance": "native"}
```

#### DELETE `/runs/{run_id}`
**Header:** `X-Run-Secret: <secret>`

**Response:**
```json
{"state": "cancelled"}
```

### Static Files

- `GET /` → SPA index.html
- `GET /{path}` → Static assets from `/app/web/dist`
- `GET /data/v1/*` → Research data (ETag, gzip)

---

## Error Responses

All errors follow this format:

```json
{
  "error": {
    "code": "validation_failed",
    "message": "Validation failed",
    "details": [
      {"path": "temperature", "code": "out_of_range", "message": "must be ≤ 2.0", "limit": 2.0, "value": 3.5}
    ],
    "request_id": "req_abc123",
    "retry_after_s": null
  }
}
```

### Common Error Codes

| Code | HTTP | Description |
|------|------|-------------|
| `validation_failed` | 422 | Request validation failed |
| `unknown_model` | 404 | Model not found |
| `model_unavailable` | 409 | Model not available |
| `rate_limited` | 429 | Per-IP limit exceeded |
| `queue_full` | 503 | Queue at capacity |
| `maintenance` | 503 | Service under maintenance |
| `run_not_found` | 404 | Run ID or secret invalid |
| `internal` | 500 | Internal server error |

---

## Rate Limits

| Limit | Scope | Value |
|-------|-------|-------|
| Request body | Per request | 64 KB |
| Input text | Per pane | 2000 chars |
| History turns | Per pane | 6 |
| History chars | Per pane | 4000 |
| Max new tokens | Per pane | 160 |
| Generation deadline | Per run | 60s |
| Queue depth | Global | 8 |
| Active generations | Global | 1 |
| Active per IP | Per IP | 1 |
| Queued per IP | Per IP | 1 |
| Runs per 10 min | Per IP | 20 |
| Open SSE streams | Per IP | 2 |
| Queue wait max | Per run | 120s |
| SSE disconnect grace | Per stream | 20s |
| Result retention | Per run | 120s |

---

## Compare Mode

- **Mode:** `compare` in `/runs` request
- **Panes:** Exactly 2 (a, b)
- **Execution:** Sequential (pane a, then pane b)
- **Isolation:** Separate RNG, history, calculator state per pane
- **Linked settings:** Optional config sync
- **Shared prompt:** Optional same input for both panes

---

## Provenance Values

| Value | Description |
|-------|-------------|
| `native` | Model-generated tokens |
| `calculator` | Exact math computation |
| `lookup` | Retrieved evidence |
| `forced` | Externally forced tokens |
| `mixed` | Multiple sources combined |

---

## Stop Reasons

| Reason | Description |
|--------|-------------|
| `eos` | End-of-sequence token |
| `max_tokens` | Reached max_new_tokens |
| `cancelled` | Client cancelled |
| `time_limit` | Exceeded deadline |
| `repetition` | Repetition guard triggered |
| `short_repetition` | Short cycle detected |
| `sentence_repetition` | Sentence repeated |
| `tool_route` | Calculator/lookup route |
| `constraint_error` | Sampling constraints violated |

---

## Rate Limit Headers

| Header | Description |
|--------|-------------|
| `X-RateLimit-Limit` | Requests allowed |
| `X-RateLimit-Remaining` | Requests remaining |
| `X-RateLimit-Reset` | Unix timestamp of reset |
| `Retry-After` | Seconds until retry (on 429) |

---

## CORS

- Closed by default
- Configure via `LIFELM_ALLOWED_ORIGINS` env var
- Credentials not allowed