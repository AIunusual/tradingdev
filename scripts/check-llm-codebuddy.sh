#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    cat <<'EOF'
Usage: scripts/check-llm-codebuddy.sh [pytest options]

The provider is fixed to codebuddy; do not pass it as a positional argument
or with --llm-provider (both forms are rejected).
Run the CodeBuddy-only live LLM check through the isolated MCP bridge.
Defaults:
  model:     default-model
  timeout:   1800 seconds
  selection: test_natural_request_recovers_saved_report_version

Also wired: test_llm_clarifies_ambiguous_reply_then_honors_decline,
test_llm_previews_then_cleans_only_authorized_drafts, only the
test_remote_http_reading_and_followup[report-True] parameter case (-k report-True),
only test_llm_authors_backtests_and_queries_results[sma]
  (-k "authors_backtests_and_queries_results and sma"), and only
  test_novice_missing_input_asks_before_work[strategy_idea]
  (-k "novice_missing_input_asks_before_work and strategy_idea").
Override defaults with CODEBUDDY_MODEL, CODEBUDDY_TIMEOUT and
CODEBUDDY_SELECTION, or pass the options explicitly:
  scripts/check-llm-codebuddy.sh --llm-model default-model \
    -k natural_request_recovers_saved_report_version --llm-timeout 1800
Later options win. Requires 'codebuddy /login' with the international (.ai)
account.
EOF
    exit 0
fi

if [[ ${1:-} == "codebuddy" ]]; then
    echo "scripts/check-llm-codebuddy.sh already selects the codebuddy provider; omit the positional 'codebuddy' argument." >&2
    echo "Run: scripts/check-llm-codebuddy.sh [pytest options]" >&2
    exit 2
fi

for argument in "$@"; do
    if [[ $argument == "--llm-provider" || $argument == --llm-provider=* ]]; then
        echo "scripts/check-llm-codebuddy.sh already selects the codebuddy provider; omit --llm-provider." >&2
        echo "Run: scripts/check-llm-codebuddy.sh [pytest options]" >&2
        exit 2
    fi
done

model="${CODEBUDDY_MODEL:-default-model}"
timeout="${CODEBUDDY_TIMEOUT:-1800}"
selection="${CODEBUDDY_SELECTION:-test_natural_request_recovers_saved_report_version}"

exec "${TRADINGDEV_CHECK_PYTHON:-.venv/bin/python}" -u -m tooling.llm_check codebuddy \
    --llm-model "$model" \
    --llm-timeout "$timeout" \
    -k "$selection" \
    "$@"
