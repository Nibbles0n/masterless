# W1e (STAGE2_PLAN.md): ECO with Muon made fair. One A100, in /content/ml, script s2d_gpt2.py.
# Phase 0: memory and step time, each run alone. Phase 1: tuning (10M tokens, seed 1), pick by script with one edge
# extension. Phase 2: 100M-token runs, three at a time.
set -u
cd /content/ml
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__)"
python - <<'PY'
import s2d_gpt2 as S
for n in ("fineweb_train_000001.bin", "fineweb_val_000000.bin"):
    S.load_shard(n)
S.fetch(S.GPT2_URL, "gpt2.safetensors")
print("data ready")
PY
OUT=/content/ml/runs/s2/W1e
mkdir -p $OUT/mem $OUT/tune
pack() { tar czf /content/W1e.tar.gz -C /content/ml/runs/s2 W1e; }
run() {  # run DIR NAME args...
    local d=$1 name=$2; shift 2
    python s2d_gpt2.py --deterministic --out $d "$@" > $d/$name.log 2>&1
    echo "$(date -u +%H:%M:%S) done $name: $(tail -1 $d/$name.log)"
}
lanes() {  # lanes LISTFILE: three lanes over the lines "DIR NAME args..."
    for n in 0 1 2; do
        ( i=0; while read -r d name args; do
              [ $((i % 3)) -eq $n ] && run $d $name $args
              i=$((i + 1))
          done < $1 ) &
    done
    wait
    pack
}

# Phase 0: alone on the GPU, 50 steps of the P1-length schedule, seed 1
for arm in q4_t8_m8 q4_t8_m8_f8 q4_float_copy; do
    run $OUT/mem $arm --arm $arm --muon-lr 0.001 --steps 3050 --stop-at 50 --eval-windows 16
done
pack

# Phase 1: tuning
: > /content/ml/tune.list
for arm in eco_muon_q4_rtn eco_muon_q4; do for lr in 0.0003 0.001 0.003; do
    echo "$OUT/tune ${arm}_$lr --arm $arm --muon-lr $lr --steps 305 --ns-dtype fp32" >> /content/ml/tune.list
done; done
lanes /content/ml/tune.list
pick() {  # pick ARM [final]: best final loss over the tuning runs present; prints the lr, or "EXT lr" for the one
    # edge step (never after the extension: "final")
    python - "$OUT/tune" "$1" "${2:-}" <<'PY'
import json, math, os, sys
d, arm, final = sys.argv[1:4]
v = {}
for lr in ("0.0001", "0.0003", "0.001", "0.003", "0.01"):
    f = f"{d}/{arm}_lr{float(lr):g}_s1.json"
    if os.path.exists(f):
        j = json.load(open(f))
        v[lr] = math.inf if j["diverged"] or not math.isfinite(j["final_val_ce"]) else j["final_val_ce"]
best = min(v, key=v.get)
grid = ["0.0001", "0.0003", "0.001", "0.003", "0.01"]
i = grid.index(best)
lo, hi = grid[i - 1] if i > 0 else None, grid[i + 1] if i + 1 < len(grid) else None
ext = None if final else lo if lo and lo not in v and best == min(v, key=float) else hi if hi and hi not in v and best == max(v, key=float) else None
print(f"PICK {arm} {v} -> {best}" + (f"; edge, add {ext}" if ext else ""), file=sys.stderr)
print(f"EXT {ext}" if ext else best)
PY
}
: > /content/ml/ext.list
for arm in eco_muon_q4_rtn eco_muon_q4; do
    r=$(pick $arm)
    case $r in EXT*) echo "$OUT/tune ${arm}_${r#EXT } --arm $arm --muon-lr ${r#EXT } --steps 305 --ns-dtype fp32" \
        >> /content/ml/ext.list;; esac
done
[ -s /content/ml/ext.list ] && lanes /content/ml/ext.list
LR_RTN=$(pick eco_muon_q4_rtn final); LR_SR=$(pick eco_muon_q4 final)
case "$LR_RTN$LR_SR" in *EXT*) echo "pick failed: $LR_RTN $LR_SR"; exit 3;; esac
echo "TUNED eco_muon_q4_rtn $LR_RTN, eco_muon_q4 $LR_SR" | tee $OUT/tuned.txt

# Phase 2: P1 length
: > /content/ml/long.list
for s in 1 2 3; do
    echo "$OUT rtn_s$s --arm eco_muon_q4_rtn --muon-lr $LR_RTN --steps 3050 --seed $s --ns-dtype fp32" >> /content/ml/long.list
    if [ "$LR_SR" != 0.001 ] || [ $s -ne 1 ]; then
        echo "$OUT sr_s$s --arm eco_muon_q4 --muon-lr $LR_SR --steps 3050 --seed $s --ns-dtype fp32" >> /content/ml/long.list
    fi
done
echo "$OUT frozen_s1 --arm q4_float_copy --muon-lr 0 --steps 3050 --seed 1" >> /content/ml/long.list
lanes /content/ml/long.list
n=$(ls $OUT/*_s[123].json | wc -l)
echo "ALL DONE, $n long result files"
