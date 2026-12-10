# M1 (STAGE2_PLAN.md): masked update, 10M tokens, Muon lr 1e-3, seeds 1-3, one T4. Runs in /content/ml.
set -u
cd /content/ml
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__)"
python - <<'PY'
import s2c_gpt2 as S
for n in ("fineweb_train_000001.bin", "fineweb_val_000000.bin"):
    S.load_shard(n)
S.fetch(S.GPT2_URL, "gpt2.safetensors")
print("data ready")
PY
OUT=/content/ml/runs/s2/M1
mkdir -p $OUT
# Two lanes (a T4 has 16 GB, about 6 GB per run). Seed 1's four runs first, then seed 2's, then seed 3's.
JOBS=()
for s in 1 2 3; do for arm in q4_float_copy q4_t4_m8_hysx0.5 q4_float_copy_caut q4_t4_m8_hysx0.5_caut; do
    JOBS+=("$arm $s"); done; done
lane() {
    local n=$1 i
    for ((i = n; i < ${#JOBS[@]}; i += 2)); do
        set -- ${JOBS[$i]}
        python s2c_gpt2.py --deterministic --out $OUT --arm $1 --muon-lr 0.001 --steps 305 --seed $2 \
            > $OUT/${1}_s$2.log 2>&1
        echo "$(date -u +%H:%M:%S) done $1 s$2: $(tail -1 $OUT/${1}_s$2.log)"
        tar czf /content/M1.tar.gz -C /content/ml/runs/s2 M1
    done
}
lane 0 &
lane 1 &
wait
tar czf /content/M1.tar.gz -C /content/ml/runs/s2 M1
n=$(ls $OUT/*_s[123].json 2>/dev/null | wc -l)
echo "ALL DONE, $n of 12 result files"
[ "$n" -eq 12 ]
