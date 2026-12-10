# Shared by the Wave 2d job (STAGE2_PLAN.md, Wave 2d). Runs on the Colab VM in /content/ml.
# A copy of w2c_common.sh (packages pinned as Wave 2b); rl() also takes the script and its expected seconds.
set -u
cd /content/ml
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
JOB_T0=$(date +%s)
source /content/ml/runs/s2/jobs/w2d_budget.sh   # BUDGET_H, from the owner's cap
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q vllm==0.32.0 transformers==5.19.0 torch==2.13.0 flash-linear-attention==0.6.0 fla-core==0.6.0 pyarrow \
    > /content/pip.log 2>&1 || { tail -30 /content/pip.log; exit 2; }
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
OUT=/content/ml/runs/s2/W2d
PT=/content/w2dpt  # saved weights: stay on the VM, never packed
mkdir -p $OUT $PT
RL="--opt muon --gen vllm --questions 32 --muon-lr 4e-5 --steps 200 --tag _lr4e-5 --out $OUT"  # P5's settings
fits() {  # fits SECONDS BUDGET_H: would a step of SECONDS still end inside this runtime's budget?
    [ $(( $(date +%s) - JOB_T0 + $1 )) -le $(awk "BEGIN{print int($2 * 3600)}") ]
}
rl() {  # rl NAME EXPECTED_S SCRIPT args...: one RL run, log in OUT/NAME.log; skipped if it would end past the budget
    local name=$1 est=$2 script=$3; shift 3
    if ! fits "$est" "$BUDGET_H"; then echo "$(date -u +%H:%M:%S) BUDGET: skipped $name" | tee -a $OUT/skipped.txt; return 1; fi
    python $script $RL "$@" > $OUT/$name.log 2>&1
    local ex=$?
    echo "$(date -u +%H:%M:%S) done $name (exit $ex): $(tail -1 $OUT/$name.log)"
    return $ex
}
