# Wave 1, job A: gate, then the W1a grid (3 carry bits x 3 variants x 2 rates + float copy at both rates), seed 1.
source /content/ml/common.sh
OUT=/content/ml/runs/s2/W1a
gate "$OUT" || { tar czf /content/W1a.tar.gz -C /content/ml/runs/s2 W1a; exit 3; }
lane() {  # one learning rate per lane, the two lanes run at once
    local lr=$1
    [ -f "$OUT/q4_float_copy_lr${lr}_s1.json" ] || run "$OUT" fc_$lr --arm q4_float_copy --muon-lr "$lr" --steps 305
    for b in 4 6 8; do for v in "" _odd _hys; do
        a=q4_t${b}_m8$v
        [ -f "$OUT/${a}_lr${lr}_s1.json" ] || run "$OUT" ${a}_$lr --arm "$a" --muon-lr "$lr" --steps 305
    done; done
}
lane 0.001 &
lane 0.0001 &
wait
tar czf /content/W1a.tar.gz -C /content/ml/runs/s2 W1a
echo ALL DONE
