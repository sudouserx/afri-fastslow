#!/usr/bin/env bash
# Prepare a GPU machine for a session: Python environment, vLLM matched to the CUDA
# driver, and all model weights downloaded in advance.
#
#   bash scripts/setup_gpu.sh            # environment + model downloads
#   SKIP_DOWNLOAD=1 bash scripts/setup_gpu.sh
#
# Requires HF_TOKEN in the environment (FLORES+ is gated; accept its terms on the Hub first).
set -euo pipefail
cd "$(dirname "$0")/.."

export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}

retry() {  # retry <n> <command...>
  local n=$1; shift
  for i in $(seq 1 "$n"); do "$@" && return 0; echo "Attempt $i/$n failed: $*" >&2; sleep $((i * 10)); done
  return 1
}

if ! command -v uv >/dev/null 2>&1; then
  retry 3 bash -c "curl -LsSf https://astral.sh/uv/install.sh | sh"
  export PATH="$HOME/.local/bin:$PATH"
fi

[ -d .venv ] || uv venv .venv --python 3.12
# shellcheck disable=SC1091
source .venv/bin/activate

# vLLM wheels on PyPI target the newest CUDA; use the CUDA 12.8 build on older drivers.
CUDA_MAJOR=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -1)
if [ "${CUDA_MAJOR:-0}" -ge 13 ]; then VLLM_SPEC="vllm"; else VLLM_SPEC="vllm==0.11.0"; fi
echo "CUDA driver major version: ${CUDA_MAJOR:-unknown} -> installing ${VLLM_SPEC}"

install() {
  uv pip install "$@" || pip install "$@"
}
retry 3 install "${VLLM_SPEC}" -r requirements/gpu.txt hf_transfer
retry 3 install -e . --no-deps

python - <<'PY'
import torch, vllm
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}")
print(f"vllm {vllm.__version__}")
PY

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  python -m fastslow pin-models
  python - <<'PY'
import yaml
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download

lock = yaml.safe_load(open("configs/models.lock.yaml"))
models = yaml.safe_load(open("configs/models.yaml"))["models"]
exp = yaml.safe_load(open("configs/experiment.yaml"))
jobs = [(spec["repo"], lock["revisions"].get(mid)) for mid, spec in models.items()]
jobs.append((exp["nllb"]["model"], lock.get("extra", {}).get("nllb")))

def fetch(job):
    repo, rev = job
    snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.bin"]
                      if repo.startswith("facebook/nllb") else ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    return repo

with ThreadPoolExecutor(4) as pool:
    for repo in pool.map(fetch, jobs):
        print(f"downloaded {repo}")

from datasets import load_dataset
for lang in ["eng", "fra", "amh", "ewe", "hau", "ibo", "kin", "lin", "lug", "orm", "sna", "sot", "swa",
             "twi", "vai", "wol", "xho", "yor", "zul"]:
    load_dataset("masakhane/afrimgsm", lang, split="test")
print("AfriMGSM cached")
PY
fi
echo "Setup complete. Activate with: source .venv/bin/activate"
