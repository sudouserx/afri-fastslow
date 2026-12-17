#!/usr/bin/env bash
# One-time setup on the rented GPU VM.  Usage: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi || { echo "No NVIDIA GPU/driver visible - is this the GPU VM?"; exit 1; }

# vLLM wheels target Python 3.10-3.12; uv fetches a matching Python if the system one differs.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user -q uv 2>/dev/null \
    || python3 -m pip install --user -q --break-system-packages uv 2>/dev/null \
    || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv   # re-runs keep the existing venv
# shellcheck disable=SC1091
source .venv/bin/activate
# Latest vLLM is built for CUDA 13 (NVIDIA driver r580+). Older drivers get a CUDA 12 build.
CUDA_MAJOR=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+" | grep -oE "[0-9]+$" || echo 0)
if [ "${VLLM_SPEC:-}" != "" ]; then
  echo "Using VLLM_SPEC=$VLLM_SPEC"
elif [ "$CUDA_MAJOR" -ge 13 ]; then
  VLLM_SPEC="vllm"
else
  VLLM_SPEC="vllm==0.11.0"   # torch 2.8 / CUDA 12.8 wheels
  echo "Driver supports CUDA $CUDA_MAJOR.x -> installing $VLLM_SPEC"
fi

# Some cloud VMs have slow or flaky links to PyPI. Fail fast on a stalled download and retry:
# uv keeps every wheel it already finished in its cache, so each retry only fetches what's missing.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-120}       # seconds per stalled request (uv default: 30, but retries pile up)
export UV_HTTP_RETRIES=${UV_HTTP_RETRIES:-8}
export UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4}  # fewer parallel streams = fewer stalls
installed=0
for attempt in 1 2 3 4; do
  echo ">>> Installing $VLLM_SPEC + requirements (attempt $attempt/4)"
  if uv pip install "$VLLM_SPEC" -r requirements.txt; then installed=1; break; fi
  echo ">>> Download failed; retrying in 15 s (finished wheels are cached)"
  sleep 15
done
if [ "$installed" = 0 ]; then
  echo ">>> uv kept failing; falling back to pip with its own retries"
  python -m ensurepip -q 2>/dev/null || true
  python -m pip install --retries 10 --timeout 60 "$VLLM_SPEC" -r requirements.txt
fi

python - <<'PY'
import torch, vllm
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("vllm", vllm.__version__)
PY
python -m pytest -q
echo "Setup OK. Next: tmux new -s exp   then   bash scripts/run_all.sh"