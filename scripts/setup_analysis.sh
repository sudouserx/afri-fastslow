#!/usr/bin/env bash
# CPU environments for analysis (.venv-analysis) and COMET scoring (.venv-comet).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

[ -d .venv-analysis ] || uv venv .venv-analysis --python 3.12
uv pip install --python .venv-analysis/bin/python -r requirements/analysis.txt
uv pip install --python .venv-analysis/bin/python -e . --no-deps

if [ "${WITH_COMET:-1}" = "1" ]; then
  [ -d .venv-comet ] || uv venv .venv-comet --python 3.11
  uv pip install --python .venv-comet/bin/python -r requirements/comet.txt
  uv pip install --python .venv-comet/bin/python -e . --no-deps
fi
echo "Analysis: source .venv-analysis/bin/activate"
