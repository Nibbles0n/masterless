#!/bin/bash
# Wave 2 launcher (runs locally, in the background). w2_launch.sh SESSION JOB SCRIPT DEADLINE_H LOCAL_DIR [WAIT_GONE...]
#   0. with AFTER_A2S1=<session>: first waits until (a2) seed 1 has finished on that runtime, and goes on only if its
#      exam is within 2 points of P5's (a) mean, 72.302% (the plan's order: the gate's first seed before (c2), (d2))
#   1. waits until none of the sessions WAIT_GONE is listed by `colab sessions` (the account's A100 is busy until then)
#   2. asks for an A100 every 5 minutes for at most 8 hours (never another GPU type); gives up with exit 9
#   3. uploads the code bundle and unpacks it in /content/ml; on any failure here it stops the runtime (exit 8)
#   4. colab-job start SESSION JOB /content/ml/runs/s2/jobs/JOB.sh, then colab-job watch (it downloads
#      /content/W2X.tar.gz and the log, stops the runtime, and its exit code becomes this script's)
# Prints "STARTED <session>" once the job runs. Every remote call is under timeout; tokens are redacted.
set -u
S=$1; JOB=$2; SCRIPT=$3; DL=$4; DIR=$5; shift 5
BUNDLE=/tmp/claude-1000/-home-ubuntu-masterless/7d438534-36c3-490b-a28e-a9498069fa5c/scratchpad/w2code.tar.gz
red() { sed -E 's/token=[^ &]*/token=REDACTED/g' | grep -v -i keyring; }
say() { echo "$(date -u +%H:%M:%S) $*"; }
listed() { timeout -k 10 60 colab sessions 2>&1 | red | grep -q "^\[$1\]"; }

if [ -n "${AFTER_A2S1:-}" ]; then
    while true; do
        r=$(printf 'import json, os\nf = "/content/ml/runs/s2/W2/s2_float_muon_vllm_s1_lr4e-5.json"\nprint("A2S1", json.load(open(f))["acc_end"] if os.path.exists(f) else "none")\n' \
            | timeout -k 10 120 colab exec -s "$AFTER_A2S1" --timeout 90 2>&1 | red | grep "^A2S1" | awk '{print $2}')
        if [ -n "$r" ] && [ "$r" != none ]; then
            say "(a2) seed 1 exam: $r"
            python3 -c "import sys; sys.exit(0 if abs(float('$r') - 0.72302) <= 0.02 else 1)" \
                || { say "NOT STARTING: (a2) seed 1 is more than 2 points from P5's (a)"; exit 7; }
            break
        fi
        listed "$AFTER_A2S1" || { say "NOT STARTING: $AFTER_A2S1 ended before (a2) seed 1 was read"; exit 7; }
        sleep 300
    done
fi
for w in "$@"; do
    while listed "$w"; do sleep 120; done
    say "$w is gone"
done
t0=$(date +%s)
until listed "$S"; do
    timeout -k 10 600 colab new --gpu A100 -s "$S" 2>&1 | red | tail -1
    listed "$S" && break
    [ $(( $(date +%s) - t0 )) -ge 28800 ] && { say "GAVE UP: no A100 in 8 hours"; exit 9; }
    sleep 300
done
say "allocated $S: $(timeout -k 10 60 colab sessions 2>&1 | red | grep "^\[$S\]")"
fail() { say "setup failed: $*"; timeout -k 10 120 colab stop -s "$S" 2>&1 | red | tail -1; listed "$S" && say "STOP DID NOT TAKE"; exit 8; }
timeout -k 10 900 colab upload -s "$S" "$BUNDLE" /content/w2code.tar.gz 2>&1 | red | tail -1
printf 'import tarfile, os\nos.makedirs("/content/ml", exist_ok=True)\ntarfile.open("/content/w2code.tar.gz").extractall("/content/ml")\nprint("UNPACKED", sorted(os.listdir("/content/ml")))\n' \
    | timeout -k 10 180 colab exec -s "$S" --timeout 150 2>&1 | red | grep UNPACKED || fail "unpack"
alive() {  # prints ALIVE if /content/JOB.pid names a running process (a start whose exec reply was lost)
    printf 'import os\np = "/content/%s.pid"\nok = os.path.exists(p) and os.path.exists("/proc/" + open(p).read().strip())\nprint("ALIVE" if ok else "NOTALIVE")\n' "$JOB" \
        | timeout -k 10 120 colab exec -s "$S" --timeout 90 2>&1 | red | grep -E "^(ALIVE|NOTALIVE)"
}
started=0
for t in 1 2 3; do
    CALL_TIMEOUT=300 colab-job start "$S" "$JOB" "/content/ml/runs/s2/jobs/$SCRIPT" 2>&1 | red
    [ "${PIPESTATUS[0]}" = 0 ] && { started=1; break; }
    sleep 20
    a=$(alive); say "start try $t failed; job process: ${a:-no answer}"
    [ "$a" = ALIVE ] && { started=1; break; }
done
[ $started = 1 ] || fail "colab-job start"
say "STARTED $S"
POLL=300 colab-job watch "$S" "$JOB" "$DL" "$DIR" "/content/$JOB.tar.gz" 2>&1 | red
exit "${PIPESTATUS[0]}"
