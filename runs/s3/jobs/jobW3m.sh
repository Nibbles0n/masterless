# W3m (STAGE2_PLAN.md, W3m): measure Wave 3 before planning it. One Vast A100 80GB, Qwen3.5-4B, s3_rl.py (packed
# storage), Wave 2d's RL settings, 10 steps per run. No pass lines. Records memory, time per step (generation, training,
# optimizer + weight copy), GPU use every 5 s, and the start's exam scores (GSM8K, MATH-500, 16-bit and 4-bit).
# Runs in /content/ml (the Vast server unpacks the code there). Packs /content/W3M.tar.gz after every step (no .pt).
# A budget guard (BUDGET_S from the job's own start) skips a run that would end past it; GPTQ (last) is skipped first.
set -u
cd /content/ml
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
T0=$(date +%s)
BUDGET_S=7400   # 2.06 h: run_job's max_hours 2.3 less 14 min for the last pack and margins
OUT=/content/ml/runs/s3/W3m
PT=/content/w3mpt   # saved weights and the GPTQ start: stay on the machine, never packed
mkdir -p $OUT $PT
pack() { tar czf /content/W3M.tar.gz -C /content/ml/runs/s3 --exclude='*.pt' W3m; }
log() { echo "$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }

nvidia-smi > $OUT/nvidia_smi.txt 2>&1
df -h /content /root > $OUT/disk.txt 2>&1
log "pip start"
# The image's Debian Python ships PyJWT and blinker without pip records, so pip cannot replace them (first launch,
# 2026-12-08: "Cannot uninstall PyJWT 2.7.0"). Install pip's own copies over them first.
pip install -q --ignore-installed PyJWT blinker > $OUT/pip_pre.log 2>&1 || { log "pip pre failed"; tail -30 $OUT/pip_pre.log; pack; exit 2; }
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
print("env ok: torch", torch.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)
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
python - > $OUT/versions.json <<'PY'
import json, importlib.metadata as m, torch
v = {k: (torch.__version__ if k == "torch" else m.version(k)) for k in
     ("torch", "vllm", "transformers", "flash-linear-attention", "fla-core")}
print(json.dumps(dict(versions=v, gpu=torch.cuda.get_device_name(0),
                      gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1))))
PY
cat $OUT/versions.json

# GPU use, every 5 s, for the whole job: what share of the time the GPU is busy
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/gpu_samples.csv &
SAMP=$!

M=Qwen/Qwen3.5-4B
t=$(date +%s)
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$M'))" > $OUT/download.log 2>&1
log "model download exit $? in $(( $(date +%s) - t )) s"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B')" >> $OUT/download.log 2>&1
pack

B="--model $M --opt muon --gen vllm --questions 32 --muon-lr 4e-5 --steps 10 --seed 1 --out $OUT"  # Wave 2d's settings
MATHA="--task math --max-new-tokens 1536 --eval-max-new-tokens 2048 --max-model-len 2560"
run() {  # run NAME LIMIT_S args...: one s3_rl.py run; skipped if it could end past the budget; one retry on out-of-memory
    local name=$1 lim=$2; shift 2
    local left=$(( BUDGET_S - ($(date +%s) - T0) ))
    if [ $left -lt $lim ]; then log "BUDGET: skipped $name ($left s left, needs up to $lim)"; return 1; fi
    log "start $name"
    echo "$(date +%s) start $name" >> $OUT/marks.txt
    timeout $lim python s3_rl.py $B "$@" --tag _$name > $OUT/$name.log 2>&1
    local ex=$?
    if [ $ex != 0 ] && grep -q "OutOfMemoryError\|CUDA out of memory" $OUT/$name.log; then
        log "$name: out of memory; retry with --vllm-mem 0.25 --micro-tokens 8192"
        mv $OUT/$name.log $OUT/${name}_oom.log
        left=$(( BUDGET_S - ($(date +%s) - T0) ))
        if [ $left -ge $lim ]; then
            timeout $lim python s3_rl.py $B "$@" --vllm-mem 0.25 --micro-tokens 8192 --tag _${name}_m > $OUT/$name.log 2>&1
            ex=$?
        fi
    fi
    echo "$(date +%s) end $name $ex" >> $OUT/marks.txt
    log "done $name (exit $ex): $(tail -1 $OUT/$name.log | cut -c1-200)"
    pack
    return $ex
}

run ticker_gsm  1800 --arm ticker
run ticker32    1200 --arm ticker --storage fp32 --no-eval
run copy4       1200 --arm copy4 --no-eval
run float_gsm   1800 --arm float
run float_math  2100 --arm float $MATHA
run ticker_math 2100 --arm ticker $MATHA

# GPTQ for 4B (Wave 2c's script, unchanged): its time and the GPTQ start's GSM8K score. Skipped if time is short.
left=$(( BUDGET_S - ($(date +%s) - T0) ))
if [ $left -ge 2400 ]; then
    log "start gptq"
    echo "$(date +%s) start gptq" >> $OUT/marks.txt
    timeout $(( left - 120 )) python s2g_gptq_qwen.py --model $M --no-float --save-start $PT/gptq4b.pt \
        --out $OUT/gptq_start.json > $OUT/gptq.log 2>&1
    ex=$?
    echo "$(date +%s) end gptq $ex" >> $OUT/marks.txt
    log "done gptq (exit $ex): $(tail -1 $OUT/gptq.log | cut -c1-200)"
else
    log "BUDGET: skipped gptq ($left s left)"
fi
kill $SAMP 2>/dev/null
pack
log "ALL DONE"
