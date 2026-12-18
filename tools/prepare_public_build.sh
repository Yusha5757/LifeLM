#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python tools/stage_ort.py --lab "${LIFELM_ORT_LAB:-playground/browser_lab}"
(cd playground/web && npm ci --no-audit --no-fund && npm test && npm audit --omit=dev --audit-level=high && VITE_BROWSER_APP=true VITE_PRIVATE_BROWSER=false npm run build)
python - <<'PY2'
from tools.stage_public_browser import inventory
from pathlib import Path
import json
p=Path('playground/web/dist'); print(json.dumps(inventory(p.resolve()),indent=2))
PY2
# The owner reviews inventory and supplies separately hash-bound approvals before stage_public_browser.py.
