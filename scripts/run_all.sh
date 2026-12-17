#!/usr/bin/env bash
# Smoke test (5 items/lang) -> full run -> analysis -> results tarball.
# Usage:  bash scripts/run_all.sh
# Override with env vars, e.g.
#   MODEL=Qwen/Qwen3-14B bash scripts/run_all.sh
#   MODEL=Qwen/Qwen3-32B TP=2 GPU_PRICE=1.5434 bash scripts/run_all.sh     # on 2x A6000
#   SMOKE=0 bash scripts/run_all.sh                                          # skip smoke test
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen3-8B}
LANGS=${LANGS:-eng,amh,orm,hau,swa,yor}
TP=${TP:-1}
GPU_PRICE=${GPU_PRICE:-1.0774}        # USD/hour; default = AGH 1x RTX6000Ada
SMOKE=${SMOKE:-1}
EXTRA=${EXTRA:-}                       # extra flags for run_experiment.py
TAG=${TAG:-$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')}

# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export TOKENIZERS_PARALLELISM=false
mkdir -p logs results

if [ "$SMOKE" = "1" ]; then
  echo ">>> Smoke test: $MODEL, 5 items per language"
  python run_experiment.py --model "$MODEL" --langs "$LANGS" --tp "$TP" --limit 5 \
      --out_dir "results/smoke-$TAG" $EXTRA 2>&1 | tee "logs/smoke-$TAG.log"
  python analyze.py --run_dir "results/smoke-$TAG" --gpu_price_per_hour "$GPU_PRICE" > /dev/null
  echo ">>> Smoke test OK (see results/smoke-$TAG/analysis/REPORT.md). Starting full run."
fi

echo ">>> Full run: $MODEL on $LANGS"
python run_experiment.py --model "$MODEL" --langs "$LANGS" --tp "$TP" \
    --out_dir "results/$TAG" $EXTRA 2>&1 | tee "logs/full-$TAG.log"
python analyze.py --run_dir "results/$TAG" --gpu_price_per_hour "$GPU_PRICE" 2>&1 | tee "logs/analyze-$TAG.log"

tar czf "results-$TAG.tgz" "results/$TAG" logs
echo ">>> Done. Report: results/$TAG/analysis/REPORT.md   Archive: results-$TAG.tgz"
