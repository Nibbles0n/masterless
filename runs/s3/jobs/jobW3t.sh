# W3t (STAGE2_PLAN.md, W3t): what one RL step costs at 4B on the G4. One Colab G4 (RTX PRO 6000, Blackwell).
# s3b_rl.py: Qwen3.5-4B, MATH, ticker, Muon lr 4e-5, round-to-nearest start, 32 questions x 8 answers, up to 1,536
# tokens, 7 steps (step 7 profiled, not timed), no exam, W4A16 NVFP4 generator refreshed in place. Runs in /content/ml.
# Results packed to /content/W3T.tar.gz (the 4-bit checkpoint stays in /content/nvfp4, not packed).
set -u
cd /content/ml
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
T0=$(date +%s)
OUT=/content/ml/runs/s3/W3t
mkdir -p $OUT
pack() { tar czf /content/W3T.tar.gz -C /content/ml/runs/s3 W3t; }
log() { echo "$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }

nvidia-smi > $OUT/nvidia_smi.txt 2>&1
free -g > $OUT/ram.txt 2>&1; nproc >> $OUT/ram.txt
log "pip start"
pip install -q vllm==0.32.0 transformers==5.19.0 torch==2.13.0 flash-linear-attention==0.6.0 fla-core==0.6.0 pyarrow \
    huggingface_hub > $OUT/pip.log 2>&1 || { log "pip failed"; tail -30 $OUT/pip.log; pack; exit 2; }
log "pip done"
conv_ok() {  # the Gated DeltaNet's conv1d needs a matching cuDNN (as w2d_common.sh)
    python - <<'PY'
import torch, torch.nn.functional as F
x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)
w = torch.randn(64, 1, 4, device="cuda", dtype=torch.bfloat16)
F.conv1d(x, w, groups=64, padding=3); torch.cuda.synchronize()
import vllm, transformers
print("env ok: torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, "transformers",
      transformers.__version__, "capability", torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
PY
}
if ! conv_ok >> $OUT/env.txt 2>&1; then
    req=$(python -c "import importlib.metadata as m; print([r.split(';')[0].strip() for r in m.requires('torch') if r.startswith('nvidia-cudnn')][0])")
    log "conv1d failed; reinstalling $req"
    pip uninstall -y -q nvidia-cudnn-cu12
    pip install -q --force-reinstall --no-deps "$req"
    conv_ok >> $OUT/env.txt 2>&1 || { log "env check failed"; cat $OUT/env.txt; pack; exit 2; }
fi
cat $OUT/env.txt
pip freeze > $OUT/pip_freeze.txt

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/gpu_samples.csv &
SAMP=$!

log "run start"
timeout 1800 python s3b_rl.py --arm ticker --task math --model Qwen/Qwen3.5-4B --gen vllm4 --opt muon --muon-lr 4e-5 \
    --questions 32 --answers 8 --max-new-tokens 1536 --max-model-len 2304 --steps 7 --profile-step 7 --no-eval \
    --seed 1 --vllm-mem 0.35 --ckpt-dir /content/nvfp4 --out $OUT --tag _w3t > $OUT/run.log 2>&1
ex=$?
kill $SAMP 2>/dev/null
log "run exit $ex: $(tail -1 $OUT/run.log | cut -c1-300)"
grep -iE "kernel|marlin|nvfp4|modelopt|KV cache|Maximum concurrency|preempt|Model loading took|CUDA graph|reload" \
    $OUT/run.log | head -80 > $OUT/vllm_notes.txt
pack
log "ALL DONE"
exit $ex
