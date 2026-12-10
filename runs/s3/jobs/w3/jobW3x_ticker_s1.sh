# Short GPU test of the real Wave 3 run path (w3_run.sh, the settings W3s chose), not a result: ticker, seed 1,
# 8 steps, full MATH-500 exams at steps 0, 4 and 8, state every 2 steps. Outputs in runs/s3/W3x/. The process crashes on purpose after step 4 (exit 17): w3_run.sh must restart it from the saved state.
ARM=ticker SEED=1 OUTROOT=runs/s3/W3x STEPS=8 EVAL_EVERY=4 CKPT_EVERY=2 EXTRA_ARGS="--crash-after 4"
source /content/ml/runs/s3/jobs/w3/w3_run.sh
