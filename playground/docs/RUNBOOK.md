# LifeLM Research Playground - Runbook

> This runbook describes the retained local server prototype. Follow the [static deployment guide](../../release/README_BROWSER.md) for the public browser build.

**Version:** 1.0
**Last Updated:** 2026-12-17
**Target:** Oracle Cloud Always Free ARM VM (2 OCPU, 12 GB RAM)

---

## Table of Contents

1. [First Deploy](#first-deploy)
2. [Routine Update](#routine-update)
3. [Rollback](#rollback)
4. [Restart](#restart)
5. [Maintenance Mode](#maintenance-mode)
6. [Model Refresh](#model-refresh)
7. [Disk/RAM Troubleshooting](#diskram-troubleshooting)
8. [Reclaimed Recovery](#reclaimed-recovery)
9. [Monthly Checks](#monthly-checks)
10. [Staging → Prod Flip](#staging--prod-flip)
11. [Site Down](#site-down)

---

## First Deploy

### Prerequisites
- Oracle Cloud ARM instance (2 OCPU, 12 GB RAM)
- Ubuntu 22.04 LTS ARM64
- Domain name configured
- GitHub repository with approvals.json

### Steps

1. **Provision infrastructure**
   ```bash
   ssh ubuntu@<instance-ip>
   sudo bash deploy/provision.sh
   ```

2. **Prepare assets** (as `lifelm` user)
   ```bash
   sudo su - lifelm
   git clone https://github.com/lifelm/playground.git LifeLM-Playground-dev
   cd LifeLM-Playground-dev
   cp /path/to/approvals.json /srv/lifelm/approvals.json
   chmod 600 /srv/lifelm/approvals.json
   cp /path/to/*.safetensors /srv/lifelm/models/
   chmod 444 /srv/lifelm/models/*.safetensors
   ```

3. **Build and deploy**
   ```bash
   make docker-build
   make docker-up
   ```

3. **Configure DNS and TLS**
   - Update `Caddyfile` with actual domain
   - Restart Caddy: `docker-compose restart caddy`

4. **Verify**
   - Run `make health`
   - Test generation via `/v1/runs` endpoint
   - Verify HTTPS works

---

## Routine Update

```bash
# As lifelm user
cd ~/LifeLM-Playground-dev
git fetch origin
git status  # Check for changes
git pull origin main
make docker-build
make docker-down
make docker-up
make health
```

**Automated via systemd:** `sudo systemctl restart lifelm-playground`

---

## Rollback

```bash
# List available backups
ls -lh /srv/lifelm/backups/

# Rollback to specific backup
./deploy/rollback.sh deploy_20261217_120000.tar.gz
```

**What rollback does:**
1. Stops current deployment
2. Backs up current state
3. Restores previous codebase
4. Rebuilds and restarts
4. Verifies health

---

## Restart

```bash
# Graceful restart
make docker-down
make docker-up

# Or via systemd
sudo systemctl restart lifelm-playground

# Check status
make health
```

---

## Maintenance Mode

```bash
# Enable (blocks new requests, finishes current)
./deploy/maintenance.sh enable

# Disable
./deploy/maintenance.sh disable

# Check status
./deploy/maintenance.sh status
```

**Behavior:**
- Returns 503 for new `/v1/runs` requests
- Allows in-flight generations to complete
- `/health` returns 503, `/ready` returns `{"ready": false}`

---

## Model Refresh

```bash
# Add new model weights
cp /path/to/new-model.safetensors /srv/lifelm/models/
chmod 444 /srv/lifelm/models/new-model.safetensors

# Update registry.json with new model entry
vim playground/registry/registry.json

# Rebuild and deploy
make docker-build
make docker-down
make docker-up
make health
```

**Registry fields to update:**
- `model_id`, `runtime_alias`, `display_name`
- `artifact.filename`, `artifact.sha256`, `artifact.size_bytes`
- `status`: set to `unverified` initially
- `artifact.source_sha256`: from conversion tool

---

## Disk/RAM Troubleshooting

### High Disk Usage
```bash
# Check usage
make disk

# Clean Docker
docker system prune -f --volumes

# Clean logs
journalctl --vacuum-time=7d

# Check large files
ncdu /srv/lifelm
```

### High Memory Usage
```bash
# Check container stats
docker stats

# Restart to free memory
make docker-down
make docker-up

# Reduce MAX_RESIDENT if needed
# Edit docker-compose.yaml: LIFELM_MAX_RESIDENT=1
make docker-up
```

### Container OOM Killed
```bash
# Check logs
docker logs lifelm-app | grep -i oom

# Increase container memory limit
# Edit docker-compose.yaml: mem_limit: 10g
make docker-up
```

---

## Reclaimed Recovery

Oracle Cloud may reclaim Always Free instances with short notice.

### Detection
- `/usr/local/bin/check-reclaim.sh` runs every 5 minutes via cron
- Checks Oracle metadata for reclaim notice
- If detected: creates `/srv/lifelm/RECLAIM_NOTICE` and enables maintenance mode

### Recovery
```bash
# If instance reclaimed and recreated:
# 1. Re-run provision.sh on new instance
# 2. Restore from backup
tar -xzf /srv/lifelm/backups/latest.tar.gz -C /home/lifelm
# 3. Re-deploy
cd ~/LifeLM-Playground-dev
make docker-build && make docker-up
```

### Pre-reclaim Checklist (run before scheduled maintenance)
```bash
./deploy/maintenance.sh backup
./deploy/maintenance.sh enable
# Wait for in-flight requests to complete
./deploy/maintenance.sh disable
```

---

## Monthly Checks

Run on 1st of each month:

```bash
# 1. Update system
sudo apt update && sudo apt upgrade -y

# 2. Update Docker images
docker pull caddy:2-alpine
docker pull python:3.11-slim
make docker-build

# 3. Rotate IP hash salt
head -c 32 /dev/urandom > /srv/lifelm/ip_salt.bin
chown lifelm:lifelm /srv/lifelm/ip_salt.bin
chmod 600 /srv/lifelm/ip_salt.bin

# 4. Check disk space
df -h /srv/lifelm

# 5. Check logs for errors
docker logs lifelm-app --since 7d | grep -i error | head -20

# 5. Verify backups
ls -lh /srv/lifelm/backups/

# 6. Test rollback
./deploy/rollback.sh --dry-run  # (implement dry-run)

# 7. Update dependencies
cd ~/LifeLM-Playground-dev
git pull origin main
pip install -e playground/server --upgrade
cd playground/web && npm update

# 8. Rotate API keys/secrets if any
# 9. Check SSL certificate expiry
openssl x509 -in /srv/lifelm/caddy/data/caddy/certificates/... -text -noout | grep "Not After"

# 10. Review Oracle Cloud billing
# Check Oracle Console > Cost Analysis
```

---

## Staging → Prod Flip

```bash
# 1. Deploy to staging (separate instance or subdomain)
# 2. Run full test suite against staging
make test
# 4. Verify all endpoints
# 5. Flip DNS or update Caddyfile
# 6. Update deployment scripts to point to new prod
# 7. Decommission old prod after verification period (48h)
```

---

## Site Down

### Immediate Response (0-5 min)

1. **Check if maintenance mode**
   ```bash
   ./deploy/maintenance.sh status
   ```

2. **Check container status**
   ```bash
   docker ps -a
   docker logs lifelm-app --tail 50
   ```

3. **Check system resources**
   ```bash
   df -h
   free -h
   docker stats --no-stream
   ```

4. **Quick restart**
   ```bash
   make docker-down
   make docker-up
   sleep 30
   make health
   ```

### Deep Investigation (5-30 min)

1. **Check logs**
   ```bash
   docker logs lifelm-app --tail 200 | grep -i error
   journalctl -u docker -n 50
   ```

2. **Check external dependencies**
   - DNS resolution: `dig your-domain.com`
   - TLS certificate: `openssl s_client -connect your-domain.com:443`
   - Oracle Cloud status: Check Oracle Console

2. **Check Oracle Cloud Console**
   - Instance status
   - Network security groups
   - Volume attachments
   - Billing status (not suspended)

3. **Escalation**
   - If Oracle issue: Open support ticket
   - If code issue: Rollback to last known good
   - If capacity issue: Scale up or reduce MAX_RESIDENT

### Post-Incident

1. Document root cause
2. Update runbook
3. Add monitoring/alerting if missing
4. Schedule post-mortem

---

## Emergency Contacts

| Role | Contact |
|------|---------|
| Primary Owner | Repository owner |
| Oracle Support | Oracle Cloud Console → Support |
| DNS Provider | Registrar support |
| SSL/TLS | Let's Encrypt / Caddy auto |

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `/srv/lifelm/approvals.json` | Public launch approval (mode 600) |
| `/srv/lifelm/ip_salt.bin` | IP hashing salt (mode 600) |
| `/srv/lifelm/MAINTENANCE` | Maintenance mode flag |
| `/srv/lifelm/models/` | Model weights (read-only) |
| `/srv/lifelm/logs/` | Application logs |
| `/home/lifelm/LifeLM-Playground-dev/` | Application code |
| `/srv/lifelm/backups/` | Deployment backups |
| `docker-compose.yaml` | Production stack |
| `Caddyfile` | Reverse proxy + TLS |
| `deploy/provision.sh` | Server provisioning |
| `deploy/deploy.sh` | Deployment |
| `deploy/rollback.sh` | Rollback |
| `deploy/maintenance.sh` | Maintenance operations |
| `deploy/measure_runtime.py` | Performance measurement |
| `Makefile` | All operations |