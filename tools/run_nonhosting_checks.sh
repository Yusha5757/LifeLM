#!/usr/bin/env bash
# Run on the owner's machine after npm dependencies are installed; no upload or deployment.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/playground/server"
OUT="${LIFELM_CHECKS_OUT:-$(dirname "$PWD")/owner-batch3-checks-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
run(){ local name="$1"; shift; echo "== $name =="; "$@" > "$OUT/$name.log" 2>&1; local rc=$?; printf '%s\n' "$rc" > "$OUT/$name.exit"; tail -5 "$OUT/$name.log"; printf 'Exit: %s\n' "$rc"; }
run python python -m pytest playground/contract/tests playground/server/tests -q
run javascript npm --prefix playground/web test
run typecheck bash -c 'cd playground/web && ./node_modules/.bin/tsc --noEmit'
run dependency_audit bash -c 'cd playground/web && npm audit --omit=dev --audit-level=low --json'
run tokenizer python tools/compare_tokenizer.py --tokenizer lifelm_v02_week_3/data/tokenizer.json --count 10000 --output "$OUT/tokenizer-parity.json"
run legacy python -m pytest lifelm_v02_week_3/inference/test_inference.py lifelm_v02_week_3/inference/test_codex_verification.py -q
printf 'Logs: %s\n' "$OUT"
for f in "$OUT"/*.exit; do [[ $(cat "$f") = 0 ]] || exit 2; done
