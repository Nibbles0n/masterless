# Wave 3 (STAGE2_PLAN.md, Wave 3): one run on one rented machine. Sourced by jobW3_<arm>_s<seed>.sh, which sets ARM
# and SEED. Runs in /content/ml (tools/vast_mcp.py unpacks the code there). Outputs in runs/s3/W3/<arm>_s<seed>/
# (downloaded every 10 minutes by tools/w3_fleet.py while the run goes, and at the end by the finisher; *.pt stays on
# the machine). Training state in /content/state (s3d_rl.py --state-dir), every 25 steps.
# Exit codes: 0 done; 2 environment; 3 out of GPU memory; 4 tripwire (not used); 5 generator differs from the trainer at the start;
# 6 wrong GPU or driver; 7 crashed again after the retries; 8 the float arm's rounding failed; 124 time limit.
set -u
cd /content/ml
source runs/s3/jobs/w3/w3_settings.sh
# Overrides for the short GPU test of this same path (jobW3x_*.sh); the 9 real job scripts set none of them.
OUTROOT=${OUTROOT:-runs/s3/W3} STEPS=${STEPS:-200} EVAL_EVERY=${EVAL_EVERY:-50} CKPT_EVERY=${CKPT_EVERY:-25}
EXTRA_ARGS=${EXTRA_ARGS:-}
RUN=${ARM}_s${SEED}
OUT=/content/ml/$OUTROOT/$RUN
mkdir -p $OUT
T0=$(date +%s)
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
log() { echo "$(date -u +%FT%TZ) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }
source runs/s3/jobs/w3/w3_env.sh
cp runs/s3/jobs/w3/w3_settings.sh $OUT/settings_used.sh
echo "$RUN" > $OUT/run_name.txt
env_setup; ex=$?
[ $ex = 0 ] || { log "environment failed (exit $ex)"; exit $ex; }

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm \
    --format=csv,noheader -l 15 > $OUT/gpu_samples.csv 2>/dev/null &
SAMP=$!
df_log() { while sleep 600; do echo "$(date -u +%FT%TZ) $(df -h / | tail -1)" >> $OUT/disk.txt; done; }
df_log & DFL=$!
trap 'kill $SAMP $DFL 2>/dev/null' EXIT

COMMON="--task math --model Qwen/Qwen3.5-4B --opt muon --muon-lr 4e-5 --questions 32 --answers 8 \
  --max-new-tokens 1536 --max-model-len 2304 --eval-max-new-tokens 1536 --eval-every $EVAL_EVERY --steps $STEPS --seed $SEED \
  --bucket $BUCKET --state-dir /content/state --ckpt-every $CKPT_EVERY --out $OUT --tag _w3 $EXTRA_ARGS"
case $ARM in
    ticker) ARGS="--arm ticker --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 $TICKER_OPTS" ;;
    copy4)  ARGS="--arm copy4 --gen vllm4 --start rtn --ckpt-dir /content/nvfp4 $COPY4_OPTS" ;;
    float)  ARGS="--arm float --gen vllm --save $FLOAT_OPTS" ;;
    *) log "unknown arm $ARM"; exit 2 ;;
esac

# Training with up to 2 restarts from the saved state after a crash. Not restarted: out of memory (3), generator
# gap (5), time limit (124): those would happen again.
LIMIT=$(awk "BEGIN{print int($RUN_HOURS * 3600)}")
attempt=0; ex=1
while :; do
    attempt=$((attempt + 1))
    left=$(( LIMIT - ($(date +%s) - T0) ))
    [ $left -gt 600 ] || { log "no time left for attempt $attempt"; ex=124; break; }
    log "train attempt $attempt start (limit ${left}s)"
    ta=$(date +%s)
    timeout --kill-after=60 $left $W3PY s3e_rl.py $COMMON $ARGS > $OUT/train_a$attempt.log 2>&1
    ex=$?
    [ $ex = 137 ] && [ $(( $(date +%s) - ta )) -lt $(( left - 30 )) ] && ex=99  # killed early (e.g. host memory): a crash
    log "train attempt $attempt exit $ex: $(grep -v '^\s*$' $OUT/train_a$attempt.log | tail -1 | cut -c1-300)"
    case $ex in
        0|3|4|5|124|137) break ;;
    esac
    if [ $attempt -ge 3 ]; then log "crashed $attempt times: stop"; ex=7; break; fi
    [ -f /content/state/state.pt ] && log "restarting from the state at step $($W3PY -c "import torch; print(torch.load('/content/state/state.pt', map_location='cpu', mmap=True, weights_only=False)['step'])" 2>/dev/null)" \
        || log "restarting from the start (no state saved yet)"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $OUT/job_events.txt
    sleep 20
done
[ $ex = 124 ] || [ $ex = 137 ] && ex=124

if [ $ARM = float ] && [ $ex = 0 ]; then
    W=$(ls $OUT/s3e_float_*_w3.pt 2>/dev/null | head -1)
    if [ -n "$W" ]; then
        log "rounding start (RTN and GPTQ, MATH-500 exams with the 4-bit kernel)"
        timeout 3600 $W3PY s3_gptq_math.py --weights $W --out $OUT/round_${RUN}.json --ckpt-dir /content/nvfp4_round \
            > $OUT/round.log 2>&1
        rx=$?
        log "rounding exit $rx: $(tail -1 $OUT/round.log | cut -c1-300)"
        [ $rx = 0 ] || ex=8
    else
        log "no saved float weights: rounding skipped"; ex=8
    fi
fi
log "ALL DONE exit $ex, $(( ($(date +%s) - T0) / 60 )) min"
exit $ex
