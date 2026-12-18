#!/usr/bin/env bash
# Execute from any directory; logs remain private. Does not download or publish.
set -u
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD:$PWD/playground/server${PYTHONPATH:+:$PYTHONPATH}"
logdir="$(mktemp -d "${TMPDIR:-/tmp}/lifelm-checks.XXXXXXXX")" || exit 1
failed=0
run() { local name="$1"; shift; printf '%q ' "$@" > "$logdir/$name.command"; printf '\n' >> "$logdir/$name.command"; "$@" > "$logdir/$name.log" 2>&1; local code=$?; echo "$code" > "$logdir/$name.exit"; printf '%s exit=%s\n' "$name" "$code"; if [ "$code" -ne 0 ]; then failed=1; fi; }
run python python -m pytest playground/contract/tests playground/server/test_contract.py playground/server/tests
run node node --test playground/web/tests/*.node.test.mjs
run legacy python -m pytest lifelm_v02_week_3/inference/test_inference.py lifelm_v02_week_3/inference/test_codex_verification.py
run tokenizer python tools/compare_tokenizer.py --tokenizer lifelm_v02_week_3/data/tokenizer.json --output "$logdir/tokenizer-parity.json"
run frontend bash -c 'cd playground/web && npm run build'
printf 'Private evidence: %s\n' "$logdir"
exit "$failed"
