# Security Documentation

> Historical server security design. See the [static release guide](../../release/README_BROWSER.md) and [security reporting](../../SECURITY.md) for the public release.

## Threat Model

### Assets
- Model weights (intellectual property)
- User prompts (privacy)
- System availability
- Server integrity

### Adversaries
- **External:** Automated scanners, scrapers, abuse
- **Internal:** Compromised dependencies, insider
- **Supply chain:** Malicious PyPI/npm packages

### Trust Boundaries
```
Internet → Caddy (TLS, WAF) → FastAPI (Validation) → Runtime (Isolation)
```

## Security Controls

### Network
| Control | Implementation |
|---------|----------------|
| TLS Termination | Caddy (Let's Encrypt, auto-renewal) |
| Reverse Proxy | Caddy → FastAPI (internal network) |
| Port Exposure | 80/443 only (Caddy), 8000 internal only |
| Firewall | UFW: 22, 80, 443 only |

### Application
| Control | Implementation |
|---------|----------------|
| Input Validation | Pydantic v2, `extra="forbid"`, strict JSON |
| Body Limits | 64 KB request body, 2000 char input |
| Schema Enforcement | JSON Schema validation on all endpoints |
| Output Encoding | JSON only, no HTML/templates |
| Security Headers | CSP, HSTS, X-Frame-Options, etc. |

### Authentication & Authorization
| Control | Implementation |
|---------|----------------|
| Authentication | None (public playground) |
| Run Isolation | CSPRNG secrets (192-bit), constant-time compare |
| Run Expiry | ≤120s after terminal event |
| Rate Limiting | HMAC-salted IP, token buckets |

### Cryptography
| Component | Algorithm | Parameters |
|-----------|-----------|------------|
| Run ID | CSPRNG | 128-bit (`run_` + 22 URL-safe chars) |
| Run Secret | CSPRNG | 192-bit (`rs_` + 32 URL-safe chars) |
| Retry Secret | CSPRNG | 192-bit (client-provided) |
| IP Hashing | HMAC-SHA256 | 256-bit key, daily rotation |
| Secret Compare | Constant-time | `hmac.compare_digest` |

### Rate Limiting
| Limit | Scope | Algorithm |
|-------|-------|-----------|
| Active generations | Global | Semaphore (1) |
| Queue depth | Global | Bounded queue (8) |
| Active per IP | Per IP | Token bucket (1) |
| Queued per IP | Per IP | Token bucket (1) |
| Run rate | Per IP/10min | Token bucket (20) |
| Open streams | Per IP | Counter (2) |

## Secure Development

### Dependencies
| Control | Implementation |
|---------|----------------|
| Pinning | `requirements.lock` + `package-lock.json` |
| Scanning | `pip-audit` / `npm audit` in CI |
| Allowlist | Only necessary dependencies |
| Updates | Monthly via dependabot |

### Code Quality
| Tool | Configuration |
|------|---------------|
| Linting | Ruff (Python), ESLint (TypeScript) |
| Type Checking | mypy strict (Python), tsc strict (TypeScript) |
| Testing | pytest + Vitest + Playwright |
| Secret Scanning | GitLeaks in CI + pre-commit |

### Container Security
| Control | Implementation |
|---------|----------------|
| Base Image | `python:3.11-slim` (Debian) |
| User | Non-root (UID 1000) |
| Filesystem | Read-only root, tmpfs for `/tmp` |
| Capabilities | Dropped all (`cap_drop: ALL`) |
| Model Mount | Read-only (`:ro`) |

## Incident Response

### Detection
| Signal | Response |
|---------|----------|
| High error rate | Alert → investigate logs |
| High latency | Alert → check resources |
| Queue backup | Auto-scale not available → maintenance mode |
| OOM kills | Alert → restart, reduce `MAX_RESIDENT` |
| Oracle reclaim | Metadata check → maintenance mode |

### Containment
```bash
# Enable maintenance mode (blocks new requests)
./deploy/maintenance.sh enable

# Emergency stop
make docker-down

# Full rollback
./deploy/rollback.sh deploy_20261217_120000.tar.gz
```

### Recovery
1. Identify root cause
2. Apply fix / rollback
3. Verify health (`make health`)
4. Disable maintenance (`./deploy/maintenance.sh disable`)
5. Document in incident log

## Vulnerability Management

### Reporting
- **Email:** security@lifelm.example.com
- **GitHub:** Security advisories
- **Response:** 48-hour acknowledgment

### Disclosure Timeline
1. Acknowledge (48h)
2. Assess (7 days)
3. Fix (30 days max)
4. Disclose (coordinated)

### Supported Versions
| Version | Supported |
|---------|-----------|
| Latest main | ✅ |
| Previous tag | Security only |

## Compliance

### Standards
- **OWASP Top 10:** Addressed (injection, broken auth, sensitive data, etc.)
- **NIST CSF:** Identify, Protect, Detect, Respond, Recover
- **GDPR:** Privacy by design, no PII, right to erasure

### Audit
- Annual dependency audit
- Annual penetration test (planned)
- Quarterly secret scan

## Secure Configuration

### Environment Variables (Secrets)
| Variable | Required | Rotation |
|----------|----------|----------|
| `LIFELM_IP_HASH_SALT_FILE` | Yes | Daily (cron) |
| `LIFELM_MAINTENANCE_FILE` | Yes | N/A |
| `LIFELM_APPROVALS_PATH` | Public mode | On approval change |
| `HF_TOKEN` | Optional | Per HF policy |

### File Permissions
| File | Owner | Mode |
|------|-------|------|
| `/srv/lifelm/approvals.json` | lifelm | 600 |
| `/srv/lifelm/ip_salt.bin` | lifelm | 600 |
| `/srv/lifelm/MAINTENANCE` | lifelm | 644 |
| `/srv/lifelm/models/*.safetensors` | lifelm | 444 |

## Security Testing

### Automated
```bash
# CI Pipeline
make test          # Unit + contract tests
make check-secrets # Secret scanning
make lint          # Static analysis
make typecheck     # Type checking
```

### Manual (Pre-Release)
```bash
# Penetration testing checklist
- [ ] SQL injection (N/A - no SQL)
- [ ] XSS (CSP + output encoding)
- [ ] CSRF (no cookies, no state)
- [ ] SSRF (no outbound requests)
- [ ] Path traversal (validated paths)
- [ ] XXE (no XML parsing)
- [ ] Deserialization (no pickle, safetensors only)
- [ ] Rate limiting bypass
- [ ] Secret leakage (log scan)
- [ ] CORS misconfiguration
```

## Compliance

| Standard | Status |
|----------|--------|
| OWASP Top 10 | ✅ Addressed |
| NIST CSF | ✅ Mapped |
| GDPR Art. 25 | ✅ Privacy by design |
| SOC 2 Type II | 📋 Planned |

## Security Contacts

| Role | Contact |
|------|---------|
| Primary | security@lifelm.example.com |
| GitHub | Security advisories |
| Oracle Cloud | Console support |

---

**Last Updated:** 2026-12-17
**Version:** 1.0
**Review Cycle:** Quarterly