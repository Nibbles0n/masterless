# W3a (STAGE2_PLAN.md): the QAT master-copy ladder on GPT-2. One A100, in /content/ml, script s2f_gpt2.py.
# Step 0: a 20-step GPU check of each new arm (compiled path); the job stops if any fails.
# Step 1: 14 runs at P1 length (100M tokens, Muon lr 1e-3), four at a time.
set -u
cd /content/ml
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__)"
python - <<'PY'
import s2f_gpt2 as S
for n in ("fineweb_train_000001.bin", "fineweb_val_000000.bin"):
    S.load_shard(n)
S.fetch(S.GPT2_URL, "gpt2.safetensors")
print("data ready")
PY
OUT=/content/ml/runs/s2/W3a
mkdir -p $OUT/gpucheck
pack() { tar czf /content/W3a.tar.gz -C /content/ml/runs/s2 W3a; }
run() {  # run DIR NAME args...
    local d=$1 name=$2; shift 2
    python s2f_gpt2.py --deterministic --out $d "$@" > $d/$name.log 2>&1
    echo "$(date -u +%H:%M:%S) done $name: $(tail -1 $d/$name.log)"
}

# Step 0: the new arms, compiled, 20 steps of the P1 schedule, seed 1; all four run, then stop if any failed
bad=""
for arm in q4_bf16copy_m8 q4_bf16copy_sr_m8 q4_fp8copy_sr_m8 q4_float_copy_m8_f8; do
    run $OUT/gpucheck $arm --arm $arm --stop-at 20 --eval-windows 16
    [ -f $OUT/gpucheck/${arm}_lr0.001_s1.json ] || bad="$bad $arm"
done
pack
[ -z "$bad" ] || { echo "GPU check failed:$bad"; exit 3; }

# Step 1: P1 length, four lanes
: > /content/ml/w3a.list
for s in 1 2 3; do
    for arm in q4_bf16copy_m8 q4_bf16copy_sr_m8 q4_fp8copy_sr_m8 q4_float_copy_m8_f8; do
        echo "$OUT ${arm}_s$s --arm $arm --seed $s" >> /content/ml/w3a.list
    done
    [ $s -ne 1 ] && echo "$OUT q4_float_copy_f8_s$s --arm q4_float_copy_f8 --seed $s" >> /content/ml/w3a.list
done
for n in 0 1 2 3; do
    ( i=0; while read -r d name args; do
          [ $((i % 4)) -eq $n ] && run $d $name $args
          i=$((i + 1))
      done < /content/ml/w3a.list ) &
done
wait
pack
n=$(ls $OUT/*_s[123].json | wc -l)
echo "ALL DONE, $n long result files (expected 14)"
[ "$n" -eq 14 ]
