# Wave 1 baseline on this GPU type: P1's q4_float_copy, seeds 1-3, 100M tokens, with P1's own script (p1_paper_gpt2.py).
source /content/ml/common.sh
OUT=/content/ml/runs/s2/base
mkdir -p "$OUT"
for s in 1 2 3; do
    python p1_paper_gpt2.py --deterministic --out "$OUT" --arm q4_float_copy --muon-lr 0.001 --seed $s --steps 3050 \
        > "$OUT/q4_float_copy_s$s.log" 2>&1 &
done
wait
for s in 1 2 3; do tail -1 "$OUT/q4_float_copy_s$s.log"; done
tar czf /content/base_fc.tar.gz -C /content/ml/runs/s2 base
echo ALL DONE
