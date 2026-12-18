#!/usr/bin/env bash
# Private, local, no training, no publishing. Resume only hash-identical exports.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/playground/server"
OLD="${LIFELM_BATCH1_ROOT:-$HOME/LifeLM-Repair-Batch1.0cGiYVHH}"
EXPORT="${LIFELM_PREVIEW_EXPORT:-$OLD/private-final-export}"
MODELS="${LIFELM_SOURCE_MODEL_DIR:-$OLD/private-models.3JliiQCq}"
ROOT="${LIFELM_VARIANTS_ROOT:-$HOME/LifeLM-Browser-Variants}"
mkdir -p "$ROOT/references"
python -c 'import onnx,onnxruntime,numpy,torch;print("ONNX",onnx.__version__,"ORT",onnxruntime.__version__,"PyTorch",torch.__version__)'
python - "$ROOT" <<'PY'
import shutil,sys
free=shutil.disk_usage(sys.argv[1]).free
print(f'Free disk: {free/2**30:.2f} GiB')
if free<2*2**30:raise SystemExit('Less than 2 GiB free: stop without deleting anything.')
PY
# On this machine the ONNX fixtures must actually execute (no dependency skips).
python -m pytest -q playground/server/tests/integration/test_weight_storage_variants.py
python tools/quantize_browser.py --source "$EXPORT" --output-root "$ROOT"
for precision in fp16 int8 int4; do
  echo "== Native reference: final $precision =="
  python tools/browser_reference_suite.py --extended --model-dir "$MODELS" --model-id final --variant "$ROOT/final/$precision" --output "$ROOT/references/final-$precision-reference.json"
done
printf '\nPrivate references: %s/references\n' "$ROOT"
export LIFELM_VARIANTS_ROOT="$ROOT" LIFELM_EXTENDED_REFERENCE=1
exec bash tools/start_private_preview.sh
