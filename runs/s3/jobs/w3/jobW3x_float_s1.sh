# Short GPU test of the real Wave 3 run path (w3_run.sh, the settings W3s chose), not a result: float, seed 1,
# 8 steps, full MATH-500 exams at steps 0, 4 and 8, state every 2 steps. Outputs in runs/s3/W3x/.
ARM=float SEED=1 OUTROOT=runs/s3/W3x STEPS=8 EVAL_EVERY=4 CKPT_EVERY=2 EXTRA_ARGS=""
source /content/ml/runs/s3/jobs/w3/w3_run.sh
