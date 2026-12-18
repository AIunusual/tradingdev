#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--usage" ) ]]; then
    echo 'Usage: GEMINI_API_KEY=... scripts/check-llm-gemini.sh --llm-model <model> [pytest options]' >&2
    echo 'Gemini API example:' >&2
    echo '  GEMINI_API_KEY=... scripts/check-llm-gemini.sh --llm-model gemini-3.8-flash \' >&2
    echo '    --llm-reasoning-effort high --llm-timeout 1800' >&2
    echo 'Single scenario example:' >&2
    echo '  GEMINI_API_KEY=... scripts/check-llm-gemini.sh --llm-model gemini-3.5-flash-lite \' >&2
    echo '    -k novice --llm-timeout 900' >&2
    exit 0
fi
exec "${TRADINGDEV_CHECK_PYTHON:-.venv/bin/python}" -u -m tooling.gemini_llm_check "$@"
