# Privacy Policy

> This document covers the older server prototype. The [current browser application](https://lifelm.vercel.app/about#privacy) processes generated prompts on the visitor’s device and fetches model assets from Hugging Face.

**Effective Date:** 2026-12-17
**Version:** 1.0

## Summary

LifeLM Research Playground is designed with privacy as a core principle. No accounts, no prompt logging, minimal data retention.

## Data We Collect

### Automatic Collection (Server-Side)
| Data | Retention | Purpose |
|------|-----------|---------|
| Salted IP hash (HMAC-SHA256) | ≤120s per run | Rate limiting |
| Request timestamps | ≤120s per run | Queue management |
| Request sizes | ≤120s per run | Abuse prevention |
| Error codes | ≤120s per run | Debugging |

**We do NOT collect:**
- Prompt text or generated text
- Model inputs/outputs
- User identifiers
- Conversation history
- Personal information

### Client-Side Storage (Browser)
| Data | Storage | Control |
|------|---------|---------|
| Conversation history | localStorage | User can clear |
| Configuration preferences | localStorage | User can reset |
| Theme preference | localStorage | User controlled |

## Data Processing

### Rate Limiting
- **Method:** HMAC-SHA256 of client IP with daily-rotated salt
- **Salt:** Stored at `/srv/lifelm/ip_salt.bin` (rotated daily via cron)
- **Raw IP:** Never stored, never logged
- **Hash:** 16-char prefix of HMAC-SHA256

### Run Data
- **Created:** On `/v1/runs` POST
- **Retained:** ≤120 seconds after terminal event (`run.completed`, `run.error`, `run.cancelled`)
- **Access:** Requires `run_secret` (192-bit CSPRNG)
- **Isolation:** Each run isolated by secret

### No Cross-Request Linking
- Each run independent
- No session cookies
- No tracking pixels
- No fingerprinting

## Data Sharing

**We do not share data with:**
- Third parties
- Advertisers
- Analytics providers
- Other users

**Exceptions:**
- Legal process (court order)
- Security incident investigation

## Your Rights

| Right | How to Exercise |
|-------|-----------------|
| Access | No personal data stored server-side |
| Rectification | N/A — no personal data stored |
| Erasure | Automatic — data expires ≤120s |
| Portability | N/A — no personal data stored |
| Object | Automatic — no tracking |

## Browser History

- Stored **only in your browser** (localStorage)
- **Never sent to server**
- **You control:** Clear via browser settings or "Clear" button in UI
- **No sync:** Not synced across devices

## Cookies

**We do not use cookies.**
- No session cookies
- No tracking cookies
- No third-party cookies

## Third-Party Services

**None.** The application is self-hosted with no external dependencies at runtime.

## Security

### Encryption
- **In transit:** TLS 1.3 (Caddy auto-HTTPS)
- **At rest:** Model weights on encrypted volume (Oracle Cloud)

### Access Control
- No authentication (public playground)
- Rate limiting via salted IP hash
- Run secrets (CSPRNG, constant-time compare)

### Auditing
- Structured JSON logs (salted IP only)
- No prompt/response logging
- Security headers on all responses

## Children's Privacy

Not directed at children under 13. No knowingly collected data from children.

## International Transfers

- Single-region deployment (Oracle Cloud region)
- No cross-border data transfers
- Model weights stored in deployment region

## Changes to This Policy

- Versioned in `disclaimer_version` (incremented on material changes)
- Announced via GitHub releases
- `GET /meta` returns current `disclaimer_version`

## Contact

For privacy questions: Open GitHub issue at https://github.com/lifelm/playground/issues

---

**Last Updated:** 2026-12-17
**Version:** 1.0
**Disclaimer Version:** 1