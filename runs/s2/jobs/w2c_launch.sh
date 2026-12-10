#!/bin/bash
# Wave 2c launcher (a copy of w2b_launch.sh; runs locally, in the background).
#   w2c_launch.sh SESSION JOB SCRIPT DEADLINE_H LOCAL_DIR [WAIT_GONE...]
#   0. with AFTER_SEEN=<session>: first waits (at most AFTER_SEEN_H hours, default 12) until that session is listed,
#      then treats it as a WAIT_GONE session (queue behind a run whose launcher has not got its A100 yet)
#   1. waits until none of the sessions WAIT_GONE is listed by `colab sessions`
#   2. asks for an A100 every 5 minutes for at most 8 hours (never another GPU type); gives up with exit 9
#   3. uploads the code bundle and unpacks it in /content/ml; on any failure here it stops the runtime (exit 8)
#   4. colab-job start (retried safely: a start whose reply was lost is detected), then colab-job watch (it downloads
#      /content/JOB.tar.gz and the log, stops the runtime, and its exit code becomes this script's)
# Prints "STARTED <session>" once the job runs. Every remote call is under timeout; tokens are redacted.
set -u
S=$1; JOB=$2; SCRIPT=$3; DL=$4; DIR=$5; shift 5
BUNDLE=/tmp/claude-1000/-home-ubuntu-masterless/7d438534-36c3-490b-a28e-a9498069fa5c/scratchpad/w2ccode.tar.gz
red() { sed -E 's/token=[^ &]*/token=REDACTED/g' | grep -v -i keyring; }
say() { echo "$(date -u +%H:%M:%S) $*"; }
listed() { timeout -k 10 60 colab sessions 2>&1 | red | grep -q "^\[$1\]"; }

if [ -n "${AFTER_SEEN:-}" ]; then  # queue behind a run whose runtime may not exist yet: wait until it has been seen
    t1=$(date +%s)
    until listed "$AFTER_SEEN"; do
        [ $(( $(date +%s) - t1 )) -ge $(( ${AFTER_SEEN_H:-12} * 3600 )) ] && { say "NOT STARTING: $AFTER_SEEN never appeared"; exit 7; }
        sleep 120
    done
    say "$AFTER_SEEN is up; waiting for it to end"
    set -- "$AFTER_SEEN" "$@"
fi
for w in "$@"; do  # gone = not listed in two checks two minutes apart (one failed listing must not start us early)
    while listed "$w" || { sleep 120; listed "$w"; }; do sleep 120; done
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
