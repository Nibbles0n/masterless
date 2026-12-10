# Shared by the Wave 2 jobs (STAGE2_PLAN.md, Wave 2). Runs on the Colab VM in /content/ml.
set -u
cd /content/ml
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q vllm==0.32.0 transformers==5.19.0 flash-linear-attention pyarrow > /content/pip.log 2>&1 \
    || { tail -30 /content/pip.log; exit 2; }
conv_ok() {  # the Gated DeltaNet's conv1d needs a matching cuDNN (p5_rl.py's top)
    python - <<'PY'
import torch, torch.nn.functional as F
x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)
w = torch.randn(64, 1, 4, device="cuda", dtype=torch.bfloat16)
F.conv1d(x, w, groups=64, padding=3); torch.cuda.synchronize()
import vllm, transformers
print("env ok: torch", torch.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)
PY
}
if ! conv_ok; then
    req=$(python -c "import importlib.metadata as m; print([r.split(';')[0].strip() for r in m.requires('torch') if r.startswith('nvidia-cudnn')][0])")
    echo "conv1d failed; reinstalling $req"
    pip uninstall -y -q nvidia-cudnn-cu12
    pip install -q --force-reinstall --no-deps "$req"
    conv_ok || exit 2
fi
OUT=/content/ml/runs/s2/W2
PT=/content/w2pt  # saved weights: stay on the VM, never packed
mkdir -p $OUT $PT
RL="--opt muon --gen vllm --questions 32 --muon-lr 4e-5 --steps 200 --tag _lr4e-5 --out $OUT"  # P5's settings
rl() {  # rl NAME args...: one s2_rl.py run, log in OUT/NAME.log
    local name=$1; shift
    python s2_rl.py $RL "$@" > $OUT/$name.log 2>&1
    echo "$(date -u +%H:%M:%S) done $name (exit $?): $(tail -1 $OUT/$name.log)"
}
