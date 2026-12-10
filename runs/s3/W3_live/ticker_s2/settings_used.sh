# Wave 3 settings, decided by the smoke tests W3s (bucket) and W3s2 (runs/s3/W3s2/decision.json) by the plan's
# rules. Final for the 9 runs.
DECIDED_BY="W3s2 decision.json"
EXPECT_GPU="NVIDIA RTX PRO 6000 Blackwell Workstation Edition"   # all 9 runs on this one GPU variant
BUCKET=256               # 256 = s3c's fixed shapes and warm-up (W3s: 7% faster, clean)
TICKER_OPTS="--micro-tokens 8192 --vllm-mem 0.35"
COPY4_OPTS="--offload --micro-tokens 8192 --vllm-mem 0.35"
FLOAT_OPTS="--micro-tokens 4096 --vllm-mem 0.20"
RUN_HOURS=5.25          # time limit of one run's training and exams (the job adds the float arm's rounding)
