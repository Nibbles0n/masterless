# Wave 3 (STAGE2_PLAN.md, Wave 3): the environment on a rented machine. Sourced by w3_run.sh.
# A fresh virtual environment (/opt/w3) with every package pinned by w3_lock.txt: W3t's Colab versions (torch 2.13.0,
# vLLM 0.32.0, transformers 5.19.0, flash-linear-attention 0.6.0, ...; 200 packages, all equal to W3t's pip freeze
# except torchaudio and torchcodec, which the runs do not use). A separate environment because the image's system
# Python refuses to replace Debian's own packages (W3m's first Vast try failed on PyJWT, runs/s3/W3m_vast).
# Then: the GPU must be the expected one (EXPECT_GPU) with a driver for CUDA 13.0; the cuDNN conv1d check of W3t; the
# model downloaded with retries. Any failure: exit 2 (environment), 6 (wrong GPU or driver).
W3PY=/opt/w3/bin/python
env_setup() {
    log "env: start"
    nvidia-smi > $OUT/nvidia_smi.txt 2>&1
    nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader > $OUT/gpu.txt 2>&1
    free -g > $OUT/ram.txt 2>&1; nproc >> $OUT/ram.txt; ldd --version 2>&1 | head -1 >> $OUT/ram.txt; df -h / /content >> $OUT/ram.txt 2>&1
    local name drv
    name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    log "env: gpu '$name' driver $drv"
    # EXPECT_GPU is a shell pattern (e.g. "*RTX PRO 6000 Blackwell*" for the smoke test, the exact name for the runs)
    if [ -n "${EXPECT_GPU:-}" ] && [[ "$name" != $EXPECT_GPU ]]; then
        log "env: WRONG GPU (want '$EXPECT_GPU')"; return 6
    fi
    if [ "${drv%%.*}" -lt 580 ]; then log "env: driver $drv is older than 580 (CUDA 13.0)"; return 6; fi
    export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=120 PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
    if ! command -v uv >/dev/null; then
        python3 -m pip install -q uv==0.12.17 > $OUT/uv_install.log 2>&1 || \
            { curl -LsSf https://astral.sh/uv/0.12.17/install.sh | sh >> $OUT/uv_install.log 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
    fi
    command -v uv >/dev/null || { log "env: no uv"; return 2; }
    local ok=0
    for k in 1 2 3; do
        rm -rf /opt/w3
        uv venv -q /opt/w3 --python 3.12 > $OUT/venv.log 2>&1 \
            && uv pip install -q --only-binary :all: --override runs/s3/jobs/w3/w3_overrides.txt --python $W3PY -r runs/s3/jobs/w3/w3_lock.txt > $OUT/pip.log 2>&1 && { ok=1; break; }
        log "env: install attempt $k failed: $(tail -3 $OUT/pip.log $OUT/venv.log | tr '\n' ' ' | cut -c1-300)"
        sleep $((30 * k))
    done
    [ $ok = 1 ] || return 2
    log "env: packages installed"
    $W3PY - > $OUT/env.txt 2>&1 <<'PY' || { log "env: check failed: $(tail -3 $OUT/env.txt | tr '\n' ' ')"; return 2; }
import torch, torch.nn.functional as F
want = {"torch": "2.13.0", "vllm": "0.32.0", "transformers": "5.19.0", "fla": None}
import vllm, transformers, fla
assert torch.__version__.split("+")[0] == want["torch"], torch.__version__
assert vllm.__version__ == want["vllm"], vllm.__version__
assert transformers.__version__ == want["transformers"], transformers.__version__
assert torch.cuda.is_available() and torch.version.cuda.startswith("13.0"), torch.version.cuda
assert torch.cuda.get_device_capability(0) == (12, 0), torch.cuda.get_device_capability(0)
x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)  # the Gated DeltaNet's conv1d (cuDNN), as W3t
w = torch.randn(64, 1, 4, device="cuda", dtype=torch.bfloat16)
F.conv1d(x, w, groups=64, padding=3); torch.cuda.synchronize()
print("env ok: torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, "transformers",
      transformers.__version__, "capability", torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
PY
    cat $OUT/env.txt
    uv pip freeze --python $W3PY > $OUT/pip_freeze.txt 2>/dev/null
    # FlashInfer (vLLM's sampler) compiles a small kernel the first time it samples, with the CUDA compiler. W3s's
    # first Vast try (2026-12-08) failed there on PyTorch's runtime image, which has no nvcc (Colab has one): the fleet
    # now uses the devel image. Build that kernel here, once, so a missing compiler is an environment failure (exit 2)
    # within minutes, and every part after this finds it built.
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; export PATH="$CUDA_HOME/bin:$PATH"
    command -v nvcc >/dev/null || { log "env: no CUDA compiler (nvcc) in $CUDA_HOME: FlashInfer cannot build its sampler"; return 2; }
    nvcc --version | tail -2 >> $OUT/env.txt
    t=$(date +%s)
    timeout 900 $W3PY -c "import flashinfer.sampling as s; s.get_sampling_module(); print('flashinfer sampling module built')" \
        > $OUT/flashinfer_build.log 2>&1 || { log "env: FlashInfer sampler build failed: $(tail -3 $OUT/flashinfer_build.log | tr '\n' ' ' | cut -c1-300)"; return 2; }
    log "env: nvcc $(nvcc --version | grep -o 'release [0-9.]*'), FlashInfer sampler built in $(( $(date +%s) - t )) s"
    # the model: Hugging Face, no token; retried with a growing pause (9 machines start within minutes of each other)
    local t=$(date +%s)
    for k in 1 2 3 4 5; do
        timeout 1200 $W3PY - > $OUT/hf_download.log 2>&1 <<'PY' && { ok=2; break; }
from huggingface_hub import snapshot_download
import os
d = snapshot_download("Qwen/Qwen3.5-4B")
n = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".safetensors"))
assert n > 7e9, f"only {n} bytes of weights"
print("model ok", d, round(n / 1e9, 2), "GB")
PY
        log "env: model download attempt $k failed: $(tail -2 $OUT/hf_download.log | tr '\n' ' ' | cut -c1-300)"
        sleep $((60 * k))
    done
    [ $ok = 2 ] || return 2
    log "env: model downloaded in $(( $(date +%s) - t )) s"
    return 0
}
