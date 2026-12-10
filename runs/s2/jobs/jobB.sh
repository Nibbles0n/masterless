# Wave 1, job B (the gate runs in job A): ECO-AdamW tuning (RTN and SR at 3e-5, 1e-4, 3e-4; 10M tokens, seed 1), then ECO-AdamW-RTN at
# its best rate at P1 length (seeds 1-3, at once), then SR at its best rate if that is not 1e-4 (seeds 1-3).
source /content/ml/common.sh
OUT=/content/ml/runs/s2/W1b
pack() { tar czf /content/W1b.tar.gz -C /content/ml/runs/s2 W1b; }
T=$OUT/tune
for arm in eco_adamw_q4_rtn eco_adamw_q4; do
    for lr in 3e-05 0.0001 0.0003; do run "$T" ${arm}_$lr --arm $arm --adamw-lr $lr --steps 305 & done
    wait
done
best() { python - "$T" "$1" <<'PY'
import glob, json, sys
rows = [json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/{sys.argv[2]}_lr*_s1.json")]
rows = [r for r in rows if r["arm"] == sys.argv[2] and not r["diverged"]]
b = min(rows, key=lambda r: r["final_val_ce"])
print(b["adamw_lr"])
PY
}
LR_RTN=$(best eco_adamw_q4_rtn); LR_SR=$(best eco_adamw_q4)
echo "BEST rtn $LR_RTN sr $LR_SR"
pack
for s in 1 2 3; do run "$OUT/long" rtn_s$s --arm eco_adamw_q4_rtn --adamw-lr "$LR_RTN" --seed $s --steps 3050 & done
wait
pack
if python -c "import sys; sys.exit(0 if abs(float('$LR_SR') - 1e-4) > 1e-12 else 1)"; then
    for s in 1 2 3; do run "$OUT/long" sr_s$s --arm eco_adamw_q4 --adamw-lr "$LR_SR" --seed $s --steps 3050 & done
    wait
fi
pack
echo ALL DONE
