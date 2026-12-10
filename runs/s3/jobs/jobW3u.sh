# W3u (STAGE2_PLAN.md, W3u): a faster trainer, drafted generation, the other arms' memory. One Colab G4.
# s3c_rl.py, Qwen3.5-4B, MATH, Muon lr 4e-5, round-to-nearest start, seed 1, no exam, vLLM at 35%:
#   (A) ticker 32 x 8, 7 steps, step 7 profiled, 32,768 tokens per micro-batch (16,384 if out of memory)
#   (B) as (A) with --spec-mtp 2, 4 steps
#   (C) copy4 8 x 8, 2 steps (again without the weight cache, then also vLLM at 25%, if out of memory)
#   (D) float (16-bit) 8 x 8, 2 steps (again with vLLM at 25% if out of memory)
#   (E) Newton-Schulz timing (runs/s3/W3u/ns_time.py)
# Runs in /content/ml; results packed to /content/W3U.tar.gz after every run.
set -u
cd /content/ml
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
T0=$(date +%s)
OUT=/content/ml/runs/s3/W3u
mkdir -p $OUT
pack() { tar czf /content/W3U.tar.gz -C /content/ml/runs/s3 W3u; }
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

M="--task math --model Qwen/Qwen3.5-4B --opt muon --muon-lr 4e-5 --answers 8 --max-new-tokens 1536 \
   --max-model-len 2304 --no-eval --seed 1 --ckpt-dir /content/nvfp4"
# run NAME TIMEOUT ARGS...: one s3c run; its exit code goes to $OUT/exits.txt (3 = out of memory, recorded)
run() {
    local name=$1 lim=$2; shift 2
    log "$name start"
    timeout $lim python s3c_rl.py "$@" --out $OUT/$name > $OUT/$name.log 2>&1
    local ex=$?
    echo "$name $ex" >> $OUT/exits.txt
    log "$name exit $ex: $(tail -1 $OUT/$name.log | cut -c1-300)"
    pack
    return $ex
}

MT=32768
run A 1200 --arm ticker --gen vllm4 $M --questions 32 --steps 7 --profile-step 7 --micro-tokens $MT --vllm-mem 0.35 --tag _a
exA=$?
if [ $exA = 3 ]; then
    MT=16384
    run A16 1200 --arm ticker --gen vllm4 $M --questions 32 --steps 7 --profile-step 7 --micro-tokens $MT --vllm-mem 0.35 --tag _a16
    exA=$?
fi
if [ $exA != 0 ]; then  # the new trainer failed for another reason: the other runs would too
    kill $SAMP 2>/dev/null
    log "A failed (exit $exA); skipping B, C, D"
    timeout 300 python runs/s3/W3u/ns_time.py $OUT/ns_time.json > $OUT/E.log 2>&1
    pack
    log "ALL DONE"
    exit 1
fi
grep -iE "kernel|marlin|nvfp4|KV cache|Maximum concurrency|preempt|Model loading took|CUDA graph|warm-up|speculative|mtp" \
    $OUT/A*.log | head -80 > $OUT/vllm_notes_A.txt
run B 900 --arm ticker --gen vllm4 $M --questions 32 --steps 4 --spec-mtp 2 --micro-tokens $MT --vllm-mem 0.35 --tag _b
grep -iE "speculative|mtp|draft|accept|KV cache|Maximum concurrency|preempt|Traceback|Error" $OUT/B.log | head -60 \
    > $OUT/vllm_notes_B.txt
run C 600 --arm copy4 --gen vllm4 $M --questions 8 --steps 2 --micro-tokens $MT --vllm-mem 0.35 --tag _c
if [ $? = 3 ]; then
    run C_nc 600 --arm copy4 --gen vllm4 $M --questions 8 --steps 2 --micro-tokens $MT --vllm-mem 0.35 --no-weight-cache --tag _c_nc
    if [ $? = 3 ]; then
        run C_nc25 600 --arm copy4 --gen vllm4 $M --questions 8 --steps 2 --micro-tokens $MT --vllm-mem 0.25 --no-weight-cache --tag _c_nc25
    fi
fi
run D 600 --arm float --gen vllm $M --questions 8 --steps 2 --micro-tokens $MT --vllm-mem 0.35 --tag _d
if [ $? = 3 ]; then
    run D25 600 --arm float --gen vllm $M --questions 8 --steps 2 --micro-tokens $MT --vllm-mem 0.25 --tag _d25
fi
kill $SAMP 2>/dev/null
log "E start"
timeout 300 python runs/s3/W3u/ns_time.py $OUT/ns_time.json > $OUT/E.log 2>&1
log "E exit $?"
pack
log "ALL DONE"
exit 0
