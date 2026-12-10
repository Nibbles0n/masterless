#!/bin/bash
# Wave 3g CPU check (STAGE2_PLAN.md, Wave 3g) on this computer (2026-12-10: these commands were run one at a time by
# hand, the good trainer run under /usr/bin/time -v), tiny random Qwen3.5 (logs/w3cpu/tiny), one process
# at a time (11 GB of memory), 2 threads. Then: python runs/s3/W3g/check/cpu_check_g.py SCRATCH
#   builder_1, builder_2  s3f_gptq_start.py twice, no --weights (the tiny model as loaded), 4 calibration examples
#   trainer_good          s3e_rl.py --start gptq --leftover trim from builder_1's start, 2 steps, --gen hf (bucket 64)
#   trainer_bad           the same from a start with one q value moved off the grid (mk_bad_start.py), --bucket 0
set -u
S=$1; R=/home/ubuntu/masterless; O=$R/runs/s3/W3g/check; PY=~/.venvs/masterless/bin/python
cd $R; mkdir -p $S
for i in 1 2; do
  $PY s3f_gptq_start.py --model logs/w3cpu/tiny --no-eval --calib 4 --threads 2 --save-start $S/start$i.pt \
      --out $O/builder_$i.json > $O/builder_$i.log 2>&1; echo "builder_$i exit $?" >> $O/exits.txt
done
C="--model logs/w3cpu/tiny --task math --gen hf --opt muon --questions 2 --answers 4 --max-new-tokens 16 --no-eval \
   --fake-reward --threads 2 --muon-lr 4e-5 --lr 4e-5 --micro-tokens 600 --max-model-len 512 --steps 2"
$PY s3e_rl.py --arm ticker $C --bucket 64 --start gptq --start-file $S/start1.pt --leftover trim --tripwire5 0.000143 \
    --out $S/t_good > $O/trainer_good.log 2>&1; echo "trainer_good exit $?" >> $O/exits.txt
$PY runs/s3/W3g/check/mk_bad_start.py $S/start1.pt $S/start_bad.pt > $O/bad_start.log 2>&1
$PY s3e_rl.py --arm ticker $C --bucket 0 --start gptq --start-file $S/start_bad.pt --leftover trim \
    --out $S/t_bad > $O/trainer_bad.log 2>&1; echo "trainer_bad exit $?" >> $O/exits.txt
