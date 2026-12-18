#!/usr/bin/env bash
# No upload, no public tunnel, no modification of Batch 1 or original repository.
set -euo pipefail
cd "$(dirname "$0")/.."
OLD="${LIFELM_BATCH1_ROOT:-$HOME/LifeLM-Repair-Batch1.0cGiYVHH}"
EXPORT="${LIFELM_PREVIEW_EXPORT:-$OLD/private-final-export}"
TOKENIZER="${LIFELM_PREVIEW_TOKENIZER:-$OLD/private-models.3JliiQCq/tokenizer.json}"
LAB="${LIFELM_ORT_LAB:-$OLD/source/playground/browser_lab}"
if [[ ! -f "$LAB/node_modules/onnxruntime-web/package.json" ]]; then
  LAB="$PWD/playground/browser_lab"
  (cd "$LAB" && npm install --no-audit --no-fund)
fi
python tools/stage_ort.py --lab "$LAB"
(cd playground/web && npm ci --no-audit --no-fund && node --test tests/*.node.test.mjs && VITE_BROWSER_APP=true VITE_PRIVATE_BROWSER=true npm run build)
args=(--port 5175)
if [[ -f "$EXPORT/manifest.private.json" && -f "$TOKENIZER" ]]; then args+=(--export "$EXPORT" --tokenizer "$TOKENIZER"); else echo 'Private export not found: attach the four files manually in Playground.'; fi
if [[ -n "${LIFELM_VARIANTS_ROOT:-}" ]]; then
  if [[ ! -d "$LIFELM_VARIANTS_ROOT" ]]; then echo 'Variant root missing' >&2; exit 2; fi
  while IFS= read -r -d '' manifest; do args+=(--export "$(dirname "$manifest")"); done < <(find "$LIFELM_VARIANTS_ROOT" -mindepth 3 -maxdepth 3 -type f -name manifest.private.json -print0)
fi
if [[ -f ../review_only/research-review.json ]]; then args+=(--research ../review_only/research-review.json); fi
if [[ -f "$OLD/private-models.3JliiQCq/final.safetensors" && -f "$TOKENIZER" && "${LIFELM_SKIP_REFERENCE:-0}" != 1 ]]; then
  mkdir -p ../private-evidence
  extra=(); if [[ "${LIFELM_EXTENDED_REFERENCE:-0}" == 1 ]]; then extra+=(--extended); fi
  if PYTHONPATH="$PWD:$PWD/playground/server" python tools/browser_reference_suite.py "${extra[@]}" --model-dir "$OLD/private-models.3JliiQCq" --model-id final --output ../private-evidence/final-reference.json; then
    args+=(--reference ../private-evidence/final-reference.json)
  else
    echo 'Native reference suite did not complete. Preview still available; release remains blocked.' >&2
  fi
fi
exec python tools/serve_private_preview.py "${args[@]}"
