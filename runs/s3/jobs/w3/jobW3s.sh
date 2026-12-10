#!/bin/bash
# W3s (STAGE2_PLAN.md, W3s): the smoke test before Wave 3's 9 runs. One rented RTX PRO 6000 Blackwell, about 75
# minutes. GPU memory sampled every 2 s per part (gpu_<part>.csv). Proves the whole path on the machine type the 9 runs will use, and measures what w3_settings.sh needs:
#   env  the pinned environment (w3_env.sh), the GPU, the model download
#   A    ticker, s3b's batching (--bucket 0), 6 steps, 32 x 8 answers, 40-problem MATH-500 exams at start and end
#   C    copy4, 3 steps, memory ladder; state saved every step, the process killed after step 1 and resumed
#   F    float, 3 steps, memory ladder, --save; then s3_gptq_math.py (round to nearest and GPTQ, 40-problem exams)
#   B    ticker, s3c's fixed shapes (--bucket 256), 6 steps, no exam: the speed comparison with A
# Ladder (first rung that runs without running out of memory, exit 3): (1) vLLM 35%, 16,384 tokens per micro-batch;
# (2) vLLM 35%, 8,192; (3) vLLM 25%, 8,192.
# Then w3s_decide.py writes decision.json and settings_proposed.sh by the rules written in the plan before the run.
# Every part runs even if an earlier one failed (each costs the same machine time; the report needs all of them).
set -u
cd /content/ml
RUN=W3s
OUT=/content/ml/runs/s3/W3s
mkdir -p $OUT
T0=$(date +%s)
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
log() { echo "$(date -u +%FT%TZ) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }
EXPECT_GPU="*RTX PRO 6000 Blackwell*"
source runs/s3/jobs/w3/w3_env.sh
env_setup; ex=$?
echo "env $ex $(( $(date +%s) - T0 ))" > $OUT/parts.txt
[ $ex = 0 ] || { log "environment failed (exit $ex)"; exit $ex; }

SAMP=
sampler() { [ -n "$SAMP" ] && kill $SAMP 2>/dev/null; SAMP=
    [ -n "${1:-}" ] || return 0
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm \
        --format=csv,noheader,nounits -l 2 > $OUT/gpu_$1.csv 2>/dev/null & SAMP=$!; }
trap 'sampler' EXIT

COMMON="--task math --model Qwen/Qwen3.5-4B --opt muon --muon-lr 4e-5 --questions 32 --answers 8 \
  --max-new-tokens 1536 --max-model-len 2304 --eval-max-new-tokens 1536 --seed 1 --tag _w3s"
RUNG_OPTS=("--vllm-mem 0.35 --micro-tokens 16384" "--vllm-mem 0.35 --micro-tokens 8192" "--vllm-mem 0.25 --micro-tokens 8192")

# part NAME LIMIT_S ARGS...: one s3d_rl.py process; logs its exit code and time in parts.txt
part() {
    local name=$1 lim=$2; shift 2
    log "$name start"
    local ta=$(date +%s)
    sampler $name
    timeout --kill-after=60 $lim $W3PY s3d_rl.py $COMMON "$@" > $OUT/$name.log 2>&1
    local e=$?
    sampler
    echo "$name $e $(( $(date +%s) - ta ))" >> $OUT/parts.txt
    log "$name exit $e: $(grep -v '^\s*$' $OUT/$name.log | tail -1 | cut -c1-300)"
    return $e
}

# A: ticker, s3b batching, the 9 runs' exam path
part A 1500 --arm ticker --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 --bucket 0 --steps 6 --eval-n 40 \
    --vllm-mem 0.35 --micro-tokens 16384 --out $OUT/A

# C: copy4 ladder, with the kill-and-resume test in whichever rung fits
for r in 0 1 2; do
    rm -rf /content/state_c
    part C_r$r 1200 --arm copy4 --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 --bucket 0 --steps 3 --no-eval \
        ${RUNG_OPTS[$r]} --state-dir /content/state_c --ckpt-every 1 --crash-after 1 --out $OUT/C_r$r
    e=$?
    [ $e = 3 ] && continue
    if [ $e = 17 ]; then
        ls -la /content/state_c >> $OUT/state_c_ls.txt 2>&1
        part C_r${r}_resume 1200 --arm copy4 --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 --bucket 0 --steps 3 \
            --no-eval ${RUNG_OPTS[$r]} --state-dir /content/state_c --ckpt-every 1 --out $OUT/C_r$r
    fi
    break
done
rm -rf /content/state_c

# F: float ladder, then the rounding script on its saved weights
for r in 0 1 2; do
    part F_r$r 1200 --arm float --gen vllm --bucket 0 --steps 3 --no-eval --save ${RUNG_OPTS[$r]} --out $OUT/F_r$r
    e=$?
    [ $e = 3 ] && continue
    W=$(ls $OUT/F_r$r/s3d_float_*_w3s.pt 2>/dev/null | head -1)
    if [ $e = 0 ] && [ -n "$W" ]; then
        log "R (rounding) start"
        ta=$(date +%s)
        sampler R
        timeout 3600 $W3PY s3_gptq_math.py --weights $W --eval-n 40 --out $OUT/R/round_W3s.json \
            --ckpt-dir /content/nvfp4_round > $OUT/R.log 2>&1
        e2=$?
        sampler
        echo "R $e2 $(( $(date +%s) - ta ))" >> $OUT/parts.txt
        log "R exit $e2: $(tail -1 $OUT/R.log | cut -c1-300)"
        rm -f $W
    fi
    break
done

# B: ticker, s3c fixed shapes and warm-up
part B 1500 --arm ticker --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 --bucket 256 --steps 6 --no-eval \
    --vllm-mem 0.35 --micro-tokens 16384 --out $OUT/B

$W3PY runs/s3/jobs/w3/w3s_decide.py $OUT > $OUT/decide.log 2>&1
dx=$?
log "decide exit $dx: $(tail -3 $OUT/decide.log | tr '\n' ' ' | cut -c1-400)"
log "ALL DONE $(( ($(date +%s) - T0) / 60 )) min"
exit $dx
