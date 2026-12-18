# Deployment Guide

> Historical FastAPI and Caddy deployment guide. The [public Vercel release](../../release/README_BROWSER.md) serves a static browser build.

## Overview

This document summarizes deployment procedures. For detailed operations, see [RUNBOOK.md](RUNBOOK.md).

## Architecture

```
Internet → Caddy (TLS) → FastAPI (8000) → Model Pool → LifeLMGPT
                    ↘ Static files (React SPA)
```

## Prerequisites

### Infrastructure
- Oracle Cloud Always Free ARM VM (2 OCPU, 12 GB RAM)
- Ubuntu 22.04 LTS ARM64
- Domain name with A record
- SSH access

### Assets
- `approvals.json` (mode 600) at `/srv/lifelm/approvals.json`
- Model weights (`*.safetensors`) at `/srv/lifelm/models/` (mode 444)
- IP hash salt at `/srv/lifelm/ip_salt.bin` (mode 600)

## Quick Deploy

```bash
# 1. Provision (run once as root)
sudo bash deploy/provision.sh

# 2. Prepare assets (as lifelm user)
sudo su - lifelm
git clone https://github.com/lifelm/playground.git LifeLM-Playground-dev
cd LifeLM-Playground-dev
cp /path/to/approvals.json /srv/lifelm/approvals.json
cp /path/to/*.safetensors /srv/lifelm/models/
chmod 444 /srv/lifelm/models/*.safetensors

# 3. Build and deploy
make docker-build
make docker-up

# 4. Configure domain
vim Caddyfile  # Replace lifelm.example.com with your domain
docker-compose restart caddy

# 5. Verify
make health
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LIFELM_ENGINE` | `real` | `real` or `fake` |
| `LIFELM_MODE` | `public` | `local` or `public` |
| `LIFELM_MODEL_DIR` | `/srv/lifelm/models` | Model weights directory |
| `LIFELM_REGISTRY_PATH` | `/app/playground/registry/registry.json` | Model registry |
| `LIFELM_MAX_RESIDENT` | `2` | Max resident models |
| `LIFELM_MAX_ACTIVE` | `1` | Max concurrent generations |
| `LIFELM_QUEUE_MAX` | `8` | Max queue depth |
| `LIFELM_IP_HASH_SALT_FILE` | `/srv/lifelm/ip_salt.bin` | IP hashing salt |
| `LIFELM_MAINTENANCE_FILE` | `/srv/lifelm/MAINTENANCE` | Maintenance flag |
| `LIFELM_DAILY_RUN_CAP` | `2000` | Daily generation limit |

### Secrets
- `approvals.json` — Public launch approval (mode 600)
- `ip_salt.bin` — IP hashing salt (mode 600, rotated daily)

## Docker Compose

```yaml
services:
  app:
    build: .
    mem_limit: 9g
    cpus: '2'
    restart: unless-stopped
    read_only: true
    tmpfs: /tmp, /home/lifelm/.cache
    volumes:
      - /srv/lifelm/models:/srv/lifelm/models:ro
      - /srv/lifelm/approvals.json:/srv/lifelm/approvals.json:ro
      - /srv/lifelm/ip_salt.bin:/srv/lifelm/ip_salt.bin:ro
      - /srv/lifelm/MAINTENANCE:/srv/lifelm/MAINTENANCE:ro
      - /srv/lifelm/logs:/srv/lifelm/logs

  caddy:
    image: caddy:2-alpine
    ports: ["80:80", "443:443", "443:443/udp"]
    volumes:
      - ./Caddyfile:/etc/caddy/Caddyfile:ro
      - /srv/lifelm/caddy/data:/data
      - /srv/lifelm/caddy/config:/config
      - /srv/lifelm/logs:/var/log/caddy
```

## Health Checks

```bash
# Liveness
curl http://localhost:8000/health

# Readiness
curl http://localhost:8000/ready

# Full check
make health
```

## Scaling

| Parameter | Default | Max | Adjustment |
|-----------|---------|-----|------------|
| `LIFELM_MAX_RESIDENT` | 2 | 2 | Reduce to 1 if OOM |
| `LIFELM_MAX_ACTIVE` | 1 | 1 | Fixed |
| `LIFELM_QUEUE_MAX` | 8 | 16 | Increase if queue full |
| `LIFELM_MAX_ACTIVE` (per IP) | 1 | 1 | Fixed |

**Note:** Horizontal scaling not supported (single-process architecture).

## Monitoring

### Health Endpoints
- `GET /health` — Liveness
- `GET /ready` — Readiness
- `GET /meta` — Metadata, limits, features

### Logs
```bash
# Application logs
docker logs lifelm-app -f

# Caddy logs
docker logs lifelm-caddy -f

# System logs
journalctl -u docker -f
```

### Metrics (Future)
- Prometheus `/metrics` endpoint
- Grafana dashboards

## Backup & Recovery

### Automated Backups
```bash
# Cron: daily at 03:00
0 3 * * * lifelm tar -czf /srv/lifelm/backups/auto_$(date +\%Y\%m\%d).tar.gz /home/lifelm/LifeLM-Playground-dev
```

### Manual Backup
```bash
make backup  # Creates timestamped backup in /srv/lifelm/backups/
```

### Recovery
```bash
# From backup
./deploy/rollback.sh deploy_20261217_120000.tar.gz

# Full rebuild
./deploy/rebuild-from-scratch.md
```

## Updates

```bash
# Update code
cd ~/LifeLM-Playground-dev
git fetch origin
git reset --hard origin/main
make docker-build
make docker-down
make docker-up

# Update dependencies
pip install -e playground/server --upgrade
cd playground/web && npm update
```

## Rollback

```bash
# List backups
ls -lh /srv/lifelm/backups/

# Rollback
./deploy/rollback.sh deploy_20261217_120000.tar.gz
```

## Troubleshooting

| Issue | Check | Fix |
|-------|-------|-----|
| Health check fails | `docker logs lifelm-app` | Restart: `make docker-down && make docker-up` |
| HTTPS fails | `docker logs lifelm-caddy` | Check Caddyfile domain, DNS |
| Models unavailable | `ls /srv/lifelm/models/` | Copy weights, check permissions |
| High memory | `docker stats` | Reduce `MAX_RESIDENT` |
| Queue full | `make health` | Wait or increase `QUEUE_MAX` |
| Rate limited | `X-RateLimit-*` headers | Wait or reduce usage |

## Security Hardening

- Read-only root filesystem
- Non-root user (UID 1000)
- Dropped capabilities (`cap_drop: ALL`)
- Model weights read-only mount
- Caddy: no directory listing, security headers
- Fail2ban on SSH
- UFW: only 22, 80, 443
- Daily IP salt rotation

## Cost Estimation

| Resource | Oracle Always Free | Notes |
|----------|-------------------|-------|
| Compute | 2 OCPU, 12 GB RAM | Free tier |
| Storage | 200 GB boot + 50 GB block | Free tier |
| Network | 10 TB/month egress | Free tier |
| **Total** | **$0/month** | Within Always Free limits |

---

## Support

- **Runbook:** [RUNBOOK.md](RUNBOOK.md)
- **Issues:** GitHub Issues
- **Security:** security@lifelm.example.com