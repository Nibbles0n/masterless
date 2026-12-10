# Wave 2b, runtime B (STAGE2_PLAN.md, Wave 2b): gate W2b-G on this runtime, the GPTQ start in the final format (a
# measurement before any RL), then (c2b) ticker and (d2b) fp32 master copy from it, seeds 1-3, interleaved.
# Starts only after runtime A's gate passed (the launcher waits for it). Packs to /content/W2BB.tar.gz (no .pt).
source /content/ml/runs/s2/jobs/w2b_common.sh
pack() { tar czf /content/W2BB.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2b; }
pip freeze > $OUT/pip_freeze_B.txt
python runs/s2/jobs/w2b_versions.py > $OUT/gate_versions_B.json; vok=$?

python s2_gptq_qwen.py --baselines --save-start $PT/gptq_start.pt --out $OUT/gptq_start.json > $OUT/gptq_start.log 2>&1
gex=$?
# Gate W2b-G on runtime B: versions + GPU, and the unrounded model's exam (the GPTQ script's "float") is exactly 721
python - $OUT $vok $gex <<'PY' | tee $OUT/gate_B.txt
import json, sys
out, vok, gex = sys.argv[1], sys.argv[2] == "0", sys.argv[3]
try:
    n = sum(int(c) for c in json.load(open(f"{out}/gptq_start.json"))["float"]["correct"])
except Exception as e:
    n = f"no exam ({e}; GPTQ script exit {gex})"
ok = vok and n == 721
print(f"GATE W2b-G runtime B: versions {'ok' if vok else 'MISMATCH'}, starting exam {n} / 1319 (want 721) -> {'PASS' if ok else 'FAIL'}")
PY
grep -q PASS $OUT/gate_B.txt || { echo "W2b-G failed on runtime B: stop"; tail -30 $OUT/gptq_start.log; pack; exit 3; }
tail -40 $OUT/gptq_start.log | grep -E "^(float|rtn|rtn_f8|gptq_f8) |share_"
# if the projection onto the format's own rule changes more than 1% of codes, measure what it costs
python -c "import json,sys; sys.exit(0 if json.load(open('$OUT/gptq_start.json'))['share_codes_changed_by_projection'] > 0.01 else 1)" \
    && python s2_gptq_qwen.py --no-project --no-float --out $OUT/gptq_start_noproject.json > $OUT/gptq_start_noproject.log 2>&1
pack

for s in 1 2 3; do
    rl c2b_s$s $BUDGET_B_H --arm ticker --seed $s --start gptq --start-file $PT/gptq_start.pt
    pack
    rl d2b_s$s $BUDGET_B_H --arm copy4 --seed $s --start gptq --start-file $PT/gptq_start.pt
    pack
done
echo "ALL DONE"
