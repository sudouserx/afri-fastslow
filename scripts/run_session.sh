#!/usr/bin/env bash
# Run the complete experiment on this machine:
#   1. smoke test: every job on 3 items per language (catches template, parsing and memory problems)
#   2. full session, skipping any model that failed the smoke test
# Results are uploaded periodically to a private Hugging Face dataset if SYNC_REPO is set.
#
#   SYNC_REPO=<user>/afri-fastslow-results MAX_HOURS=22 bash scripts/run_session.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export VLLM_WORKER_MULTIPROC_METHOD=spawn

CONFIG=${CONFIG:-configs/experiment.yaml}
SYNC_ARGS=()
[ -n "${SYNC_REPO:-}" ] && SYNC_ARGS=(--sync-repo "$SYNC_REPO")
HOURS_ARGS=()
[ -n "${MAX_HOURS:-}" ] && HOURS_ARGS=(--max-hours "$MAX_HOURS")

python -m fastslow session --config "$CONFIG" --smoke --results results/smoke
python -m fastslow session --config "$CONFIG" --results results/main \
  --exclude-failed results/smoke "${SYNC_ARGS[@]}" "${HOURS_ARGS[@]}"
