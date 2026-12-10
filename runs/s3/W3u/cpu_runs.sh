#!/bin/bash
# W3u CPU check of s3c_rl.py against s3b_rl.py on a tiny random Qwen3.5 (runs/s3/check/mk_tiny.py), 3 steps.
#   bash runs/s3/W3u/cpu_runs.sh TINY_DIR OUT_DIR    then    python runs/s3/W3u/cpu_compare.py OUT_DIR
# s3b: reference. s3c --bucket 0: the weight cache alone (must be the same bits). s3c --bucket 64: cache + fixed shapes.
set -u
T=$1; O=$2; R=$(cd "$(dirname "$0")/../../.." && pwd); PY=~/.venvs/masterless/bin/python
C="--model $T --gen hf --opt muon --questions 2 --answers 4 --max-new-tokens 16 --no-eval --fake-reward --threads 2 \
   --muon-lr 4e-5 --lr 4e-5 --save --steps 3 --hash-log --micro-tokens 600 --max-model-len 512"
run() { echo "$@" >> $O/runs.txt; "$@" > $O/$(echo "$@" | md5sum | cut -c1-8).log 2>&1 || echo "FAILED: $*" >> $O/runs.txt; }
mkdir -p $O; : > $O/runs.txt
for arm in ticker copy4 float; do
  run $PY $R/s3b_rl.py --arm $arm $C --out $O/b &
  run $PY $R/s3c_rl.py --arm $arm $C --bucket 0 --out $O/c0 &
  run $PY $R/s3c_rl.py --arm $arm $C --bucket 64 --out $O/c64 &
  wait
done
