# Wave 3g (STAGE2_PLAN.md, Wave 3g): one ticker run from a GPTQ start on one rented machine. A copy of w3_run.sh
# (ticker only); sourced by jobW3g_ticker_s<seed>.sh, which sets SEED and TRIP (the step-5 tripwire). Changes:
#   1. Before training, s3f_gptq_start.py builds the GPTQ start into $ROOT/start/gptq_start.pt (+ .sha256) and the
#      hash is copied to the output folder (start_sha256.txt), where tools/w3g_fleet.py compares the three runs'.
#      A machine that ran again after a pause keeps its disk: a start file with its .sha256 next to it is reused.
#   2. Training: s3e_rl.py --start gptq --start-file F --leftover trim --tripwire5 $TRIP.
#   3. w3g_check.py runs beside the trainer and stops it if the start is not GPTQ's values exactly or a carry was out
#      of range (exit 9), or if step 1's generator gap is above 0.01 or its share changed below 0.000172 (exit 10).
#      Judged once per run: a marker kept with the training state skips it after a resume.
#   4. The time limit is RUN_HOURS + 0.5 h (the build).
# Exit codes as w3_run.sh, plus: 9 start check failed; 10 step-1 check failed; 11 the start build failed.
# For a test on this computer: W3G_ROOT (instead of /content) and W3G_TEST=1 (no environment setup, no GPU sampling;
# W3PY must be set).
set -u
ROOT=${W3G_ROOT:-/content}
cd $ROOT/ml
source runs/s3/jobs/w3/w3_settings.sh
OUTROOT=${OUTROOT:-runs/s3/W3g} STEPS=${STEPS:-200} EVAL_EVERY=${EVAL_EVERY:-50} CKPT_EVERY=${CKPT_EVERY:-25}
EXTRA_ARGS=${EXTRA_ARGS:-} BUILD_ARGS=${BUILD_ARGS:-}
ARM=ticker
RUN=${ARM}_s${SEED}
OUT=$ROOT/ml/$OUTROOT/$RUN
START=$ROOT/start/gptq_start.pt
STATE=$ROOT/state
mkdir -p $OUT $ROOT/start
T0=$(date +%s)
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
log() { echo "$(date -u +%FT%TZ) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }
cp runs/s3/jobs/w3/w3_settings.sh $OUT/settings_used.sh
echo "$RUN" > $OUT/run_name.txt
if [ "${W3G_TEST:-0}" = 1 ]; then
    log "test mode: no environment setup"
else
    source runs/s3/jobs/w3/w3_env.sh
    env_setup; ex=$?
    [ $ex = 0 ] || { log "environment failed (exit $ex)"; exit $ex; }
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm \
        --format=csv,noheader -l 15 > $OUT/gpu_samples.csv 2>/dev/null &
    SAMP=$!
    df_log() { while sleep 600; do echo "$(date -u +%FT%TZ) $(df -h / | tail -1)" >> $OUT/disk.txt; done; }
    df_log & DFL=$!
    trap 'kill $SAMP $DFL 2>/dev/null' EXIT
fi
LIMIT=$(awk "BEGIN{print int(($RUN_HOURS + 0.5) * 3600)}")

# 1. the GPTQ start (built here; reused if this machine already built it before a pause)
if [ -s $START ] && [ -s $START.sha256 ]; then
    log "start: reusing $START (sha256 $(cat $START.sha256))"
else
    rm -f $START $START.sha256 $START.tmp
    log "start build: s3f_gptq_start.py (GPTQ of the pretrained model, no exam)"
    timeout --kill-after=60 3600 $W3PY s3f_gptq_start.py --no-eval --save-start $START --out $OUT/start_build.json \
        $BUILD_ARGS > $OUT/start_build.log 2>&1
    bx=$?
    log "start build exit $bx: $(grep -v '^\s*$' $OUT/start_build.log | tail -1 | cut -c1-300)"
    if [ $bx != 0 ] || [ ! -s $START.sha256 ]; then log "ALL DONE exit 11 (start build failed)"; exit 11; fi
fi
cp $START.sha256 $OUT/start_sha256.txt
df -h / >> $OUT/disk.txt 2>&1; free -g >> $OUT/ram_after_build.txt 2>&1

COMMON="--task math --model Qwen/Qwen3.5-4B --opt muon --muon-lr 4e-5 --questions 32 --answers 8 \
  --max-new-tokens 1536 --max-model-len 2304 --eval-max-new-tokens 1536 --eval-every $EVAL_EVERY --steps $STEPS --seed $SEED \
  --bucket $BUCKET --state-dir $STATE --ckpt-every $CKPT_EVERY --out $OUT --tag _w3g $EXTRA_ARGS"
ARGS="--arm ticker --gen vllm4 --start gptq --start-file $START --leftover trim --tripwire5 $TRIP \
  --ckpt-dir $ROOT/nvfp4 $TICKER_OPTS"

# 2. training, with up to 2 restarts from the saved state after a crash (as w3_run.sh), and the in-run checks
attempt=0; ex=1
while :; do
    attempt=$((attempt + 1))
    left=$(( LIMIT - ($(date +%s) - T0) ))
    [ $left -gt 600 ] || { log "no time left for attempt $attempt"; ex=124; break; }
    log "train attempt $attempt start (limit ${left}s)"
    ta=$(date +%s)
    rm -f $OUT/check_fail.json
    timeout --kill-after=60 $left $W3PY s3e_rl.py $COMMON $ARGS > $OUT/train_a$attempt.log 2>&1 &
    TPID=$!
    CPID=
    if [ ! -f $STATE/w3g_checks_ok ]; then
        mkdir -p $STATE
        $W3PY runs/s3/jobs/w3/w3g_check.py $OUT/train_a$attempt.log $TPID $OUT $STATE/w3g_checks_ok \
            > $OUT/check_a$attempt.log 2>&1 &
        CPID=$!
    fi
    wait $TPID
    ex=$?
    [ -n "$CPID" ] && wait $CPID
    if [ -f $OUT/check_fail.json ]; then
        grep -q '"check": "start"' $OUT/check_fail.json && ex=9 || ex=10
        log "train attempt $attempt stopped by the in-run check (exit $ex): $(cat $OUT/check_fail.json | cut -c1-300)"
        break
    fi
    [ $ex = 137 ] && [ $(( $(date +%s) - ta )) -lt $(( left - 30 )) ] && ex=99  # killed early (e.g. host memory): a crash
    log "train attempt $attempt exit $ex: $(grep -v '^\s*$' $OUT/train_a$attempt.log | tail -1 | cut -c1-300)"
    case $ex in
        0|3|4|5|124|137) break ;;
    esac
    if [ $attempt -ge 3 ]; then log "crashed $attempt times: stop"; ex=7; break; fi
    [ -f $STATE/state.pt ] && log "restarting from the saved state" || log "restarting from the start (no state saved yet)"
    [ "${W3G_TEST:-0}" = 1 ] || nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $OUT/job_events.txt
    sleep ${W3G_SLEEP:-20}
done
[ $ex = 124 ] || [ $ex = 137 ] && ex=124
log "ALL DONE exit $ex, $(( ($(date +%s) - T0) / 60 )) min"
exit $ex
