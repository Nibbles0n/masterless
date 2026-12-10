#!/bin/bash
# W3s2 (STAGE2_PLAN.md, W3s2): the shorter smoke test after W3s failed W3s-C and W3s-M. One rented RTX PRO 6000
# Blackwell, about 45 minutes. Main memory sampled every 2 s per part (ram_<part>.csv); the optimizer-only
# --offload test (runs/s3/W3/check/offload_unit.py) on the GPU after the environment. Runs s3e_rl.py (copy4 with --offload; the question-order fix) with the bucket W3s chose
# (256). GPU memory sampled every 2 s per part (gpu_<part>.csv).
#   env  the pinned environment (w3_env.sh), the GPU, the model download
#   A    ticker,  3 steps, killed after step 2 (state saved) and resumed; 40-problem MATH-500 exams at start and end
#   C    copy4 --offload, 3 steps, killed after step 2 and resumed
#   F    float,   3 steps, killed after step 2 and resumed, --save (its rounding passed in W3s-F and is not repeated)
# Ladder per arm, from the rung given: a rung is taken if the killed run exits 17, the resumed run exits 0, and the GPU
# memory peak of both is at most 95% of the card; out of memory (exit 3) or a higher peak moves to the next rung.
# Rungs: (0) vLLM 35%, 16,384 tokens per micro-batch; (1) 35%, 8,192; (2) 25%, 8,192; (3) 25%, 4,096; (4) 20%, 4,096.
# Start rungs: ticker 1 (rung 0 peaked at 91.2 GB > 90.8 in W3s), copy4 1, float 2 (rungs 0 and 1 ran out of memory).
# Then w3s2_decide.py writes decision.json and settings_proposed.sh by the rules written in the plan before the run.
set -u
cd /content/ml
RUN=W3s2
OUT=/content/ml/runs/s3/W3s2
mkdir -p $OUT
T0=$(date +%s)
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
log() { echo "$(date -u +%FT%TZ) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }
EXPECT_GPU="*RTX PRO 6000 Blackwell*"
source runs/s3/jobs/w3/w3_env.sh
env_setup; ex=$?
echo "env $ex $(( $(date +%s) - T0 ))" > $OUT/parts.txt
[ $ex = 0 ] || { log "environment failed (exit $ex)"; exit $ex; }
# U: --offload on the optimizer alone, on the GPU (pinned main memory): offload off vs on, equal bits after 5 steps
timeout 300 $W3PY runs/s3/W3/check/offload_unit.py $OUT/offload_unit_gpu.json > $OUT/offload_unit.log 2>&1
log "offload unit test exit $?"

SAMP=; RSAMP=
sampler() { [ -n "$SAMP" ] && kill $SAMP 2>/dev/null; [ -n "$RSAMP" ] && kill $RSAMP 2>/dev/null; SAMP=; RSAMP=
    [ -n "${1:-}" ] || return 0
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm \
        --format=csv,noheader,nounits -l 2 > $OUT/gpu_$1.csv 2>/dev/null & SAMP=$!
    # main memory in use (MB), every 2 s: the per-arm machine filters of the 9 runs come from these
    ( while :; do free -m | awk '/^Mem:/ {print $3}'; sleep 2; done ) > $OUT/ram_$1.csv 2>/dev/null & RSAMP=$!; }
trap 'sampler' EXIT

COMMON="--task math --model Qwen/Qwen3.5-4B --opt muon --muon-lr 4e-5 --questions 32 --answers 8 \
  --max-new-tokens 1536 --max-model-len 2304 --eval-max-new-tokens 1536 --seed 1 --tag _w3s2 --bucket 256 --steps 3"
RUNG_OPTS=("--vllm-mem 0.35 --micro-tokens 16384" "--vllm-mem 0.35 --micro-tokens 8192" "--vllm-mem 0.25 --micro-tokens 8192"
           "--vllm-mem 0.25 --micro-tokens 4096" "--vllm-mem 0.20 --micro-tokens 4096")

# part NAME LIMIT_S ARGS...: one s3e_rl.py process; logs its exit code and time in parts.txt
part() {
    local name=$1 lim=$2; shift 2
    log "$name start"
    local ta=$(date +%s)
    sampler $name
    timeout --kill-after=60 $lim $W3PY s3e_rl.py $COMMON "$@" > $OUT/$name.log 2>&1
    local e=$?
    sampler
    echo "$name $e $(( $(date +%s) - ta ))" >> $OUT/parts.txt
    log "$name exit $e: $(grep -v '^\s*$' $OUT/$name.log | tail -1 | cut -c1-300)"
    return $e
}

# peak_ok NAME...: the largest memory.used over the parts' samples is at most 95% of memory.total
peak_ok() {
    local f; for f in "$@"; do [ -s $OUT/gpu_$f.csv ] || return 1; done
    awk -F, '{u=$3+0; if (u>m) m=u; t=$4+0} END {exit !(t>0 && m<=0.95*t)}' $(for f in "$@"; do echo $OUT/gpu_$f.csv; done)
}

# ladder PREFIX FIRST_RUNG ARGS...: kill-and-resume at each rung until one passes (see the header)
ladder() {
    local p=$1 r0=$2; shift 2
    local r e e2
    for r in $(seq $r0 4); do
        rm -rf /content/state_$p
        part ${p}_r$r 1200 "$@" ${RUNG_OPTS[$r]} --state-dir /content/state_$p --ckpt-every 2 --crash-after 2 --out $OUT/${p}_r$r
        e=$?
        [ $e = 3 ] && continue
        [ $e = 17 ] || { log "$p: rung $r exit $e (not out of memory): ladder stops"; break; }
        ls -la /content/state_$p >> $OUT/state_ls.txt 2>&1
        part ${p}_r${r}_resume 1200 "$@" ${RUNG_OPTS[$r]} --state-dir /content/state_$p --ckpt-every 2 --out $OUT/${p}_r$r
        e2=$?
        [ $e2 = 3 ] && continue
        [ $e2 = 0 ] || { log "$p: rung $r resume exit $e2: ladder stops"; break; }
        if peak_ok ${p}_r$r ${p}_r${r}_resume; then echo "$p $r" >> $OUT/rungs.txt; log "$p: rung $r taken"; break; fi
        log "$p: rung $r ran but its memory peak is above 95% of the card: next rung"
    done
    rm -rf /content/state_$p
}

ladder A 1 --arm ticker --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 --eval-n 40
ladder C 1 --arm copy4 --offload --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 --no-eval
ladder F 2 --arm float --gen vllm --save --no-eval
ls -la $OUT/F_r*/s3e_float_*_w3s2.pt >> $OUT/state_ls.txt 2>&1

$W3PY runs/s3/jobs/w3/w3s2_decide.py $OUT > $OUT/decide.log 2>&1
dx=$?
rm -f $OUT/F_r*/s3e_float_*_w3s2.pt   # 8 GB; its name and presence are recorded in decision.json
log "decide exit $dx: $(tail -3 $OUT/decide.log | tr '\n' ' ' | cut -c1-400)"
log "ALL DONE $(( ($(date +%s) - T0) / 60 )) min"
exit $dx
