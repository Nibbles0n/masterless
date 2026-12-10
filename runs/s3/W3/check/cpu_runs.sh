#!/bin/bash
# Wave 3 CPU check of s3d_rl.py on a tiny random Qwen3.5 (runs/s3/check/mk_tiny.py), 4 steps, --gen hf.
#   bash runs/s3/W3/check/cpu_runs.sh TINY_DIR OUT_DIR    then    python runs/s3/W3/check/cpu_compare.py OUT_DIR
# c:   s3c_rl.py (reference)
# d:   s3d_rl.py, state saved every 2 steps (must equal c bit for bit)
# r:   s3d_rl.py, same, but the process dies after step 2 (exit 17) and is started again (must resume and equal d)
# n:   s3d_rl.py with step 3's loss made NaN (must stop at step 3 with step 2's weights)
# two: s3d_rl.py, 2 steps (the weights n must end with)
# One run at a time: this machine has 11 GB of memory.
set -u
T=$1; O=$2; R=$(cd "$(dirname "$0")/../../../.." && pwd); PY=~/.venvs/masterless/bin/python
C="--model $T --gen hf --opt muon --questions 2 --answers 4 --max-new-tokens 16 --no-eval --fake-reward --threads 2 \
   --muon-lr 4e-5 --lr 4e-5 --save --hash-log --micro-tokens 600 --max-model-len 512 --bucket 64"
run() { local name=$1; shift; echo "$name: $*" >> $O/runs.txt; "$@" > $O/$name.log 2>&1; echo "$name exit $?" >> $O/exits.txt; }
mkdir -p $O; : > $O/runs.txt; : > $O/exits.txt
for arm in ticker copy4 float; do
  run c_$arm $PY $R/s3c_rl.py --arm $arm $C --steps 4 --out $O/c/$arm
  run d_$arm $PY $R/s3d_rl.py --arm $arm $C --steps 4 --state-dir $O/d_state/$arm --ckpt-every 2 --out $O/d/$arm
  run r1_$arm $PY $R/s3d_rl.py --arm $arm $C --steps 4 --state-dir $O/r_state/$arm --ckpt-every 2 --crash-after 2 --out $O/r/$arm
  run r2_$arm $PY $R/s3d_rl.py --arm $arm $C --steps 4 --state-dir $O/r_state/$arm --ckpt-every 2 --out $O/r/$arm
  run n_$arm $PY $R/s3d_rl.py --arm $arm $C --steps 4 --nan-at 3 --out $O/n/$arm
  run two_$arm $PY $R/s3d_rl.py --arm $arm $C --steps 2 --out $O/two/$arm
done
