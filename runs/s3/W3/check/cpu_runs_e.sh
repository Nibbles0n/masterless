#!/bin/bash
# W3s2 CPU check of s3e_rl.py (STAGE2_PLAN.md, W3s2) on the tiny random Qwen3.5, 4 steps, --gen hf, the settings of
# cpu_runs.sh. Per arm: r1 = s3e, state every 2 steps, the process dies after step 2 (exit 17); r2 = started again, it
# resumes. copy4 runs with --offload. cpu_compare_e.py checks that the resumed run ends bit for bit as s3d's
# uninterrupted run d from cpu_runs.sh (rows, state hashes, saved weights): that checks the question-order fix, the
# offload and that nothing else changed, in one comparison.
#   bash runs/s3/W3/check/cpu_runs_e.sh TINY_DIR OUT_DIR    then    python runs/s3/W3/check/cpu_compare_e.py OUT_DIR S3D_OUT_DIR
# The three arms run at once (one sequence each, 2 threads each).
set -u
T=$1; O=$2; R=$(cd "$(dirname "$0")/../../../.." && pwd); PY=~/.venvs/masterless/bin/python
C="--model $T --gen hf --opt muon --questions 2 --answers 4 --max-new-tokens 16 --no-eval --fake-reward --threads 2 \
   --muon-lr 4e-5 --lr 4e-5 --save --hash-log --micro-tokens 600 --max-model-len 512 --bucket 64"
run() { local name=$1; shift; echo "$name: $*" >> $O/runs.txt; "$@" > $O/$name.log 2>&1; echo "$name exit $?" >> $O/exits.txt; }
mkdir -p $O; : > $O/runs.txt; : > $O/exits.txt
arm_seq() {
  local arm=$1 x=""; [ $arm = copy4 ] && x="--offload"
  run r1_$arm $PY $R/s3e_rl.py --arm $arm $C $x --steps 4 --state-dir $O/r_state/$arm --ckpt-every 2 --crash-after 2 --out $O/r/$arm
  run r2_$arm $PY $R/s3e_rl.py --arm $arm $C $x --steps 4 --state-dir $O/r_state/$arm --ckpt-every 2 --out $O/r/$arm
}
for arm in ticker copy4 float; do arm_seq $arm & done
wait
