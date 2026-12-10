# Wave 2b, runtime A (STAGE2_PLAN.md, Wave 2b): gate W2b-G, the GPU repeatability checks, (a2b) 16-bit RL seeds 1-3
# with weights saved, then (a2b)'s weights rounded to 4 bits in the final format (nearest and GPTQ).
# Packs to /content/W2BA.tar.gz after each step (no .pt).
source /content/ml/runs/s2/jobs/w2b_common.sh
pack() { tar czf /content/W2BA.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2b; }
pip freeze > $OUT/pip_freeze_A.txt

# Gate W2b-G: versions + GPU, and the 16-bit starting exam is exactly 721 / 1,319
python runs/s2/jobs/w2b_versions.py > $OUT/gate_versions_A.json; vok=$?
mkdir -p $OUT/gate
python s2_rl.py --arm float --opt muon --gen vllm --steps 0 --seed 1 --tag _gate --out $OUT/gate > $OUT/gate/exam_A.log 2>&1
python - $OUT $vok <<'PY' | tee $OUT/gate.txt
import json, sys
out, vok = sys.argv[1], sys.argv[2] == "0"
try:
    r = json.load(open(f"{out}/gate/s2_float_muon_vllm_s1_gate.json"))
    n = sum(int(c) for c in r["evals"][0]["correct"])
except Exception as e:
    n = f"no exam ({e})"
ok = vok and n == 721
print(f"GATE W2b-G runtime A: versions {'ok' if vok else 'MISMATCH'}, starting exam {n} / 1319 (want 721) -> {'PASS' if ok else 'FAIL'}")
PY
grep -q PASS $OUT/gate.txt || { echo "W2b-G failed on runtime A: stop"; pack; exit 3; }
pack

# Measurement (Wave 2's skipped check): does p5_rl.py repeat itself on this GPU, and does s2_rl.py --scales fp32?
C="--arm ticker --opt muon --gen hf --questions 4 --answers 4 --max-new-tokens 64 --steps 3 --no-eval --fake-reward --muon-lr 4e-5 --save"
K=$OUT/check; mkdir -p $K
python p5_rl.py $C --out $K/p5r1 > $K/p5r1.log 2>&1
python p5_rl.py $C --out $K/p5r2 > $K/p5r2.log 2>&1
python s2_rl.py $C --scales fp32 --out $K/s2r > $K/s2r.log 2>&1
python runs/s2/W2/check_p5.py $K/p5r1/p5_ticker_muon_c8_hf_s1 $K/p5r2/p5_ticker_muon_c8_hf_s1 > $K/gpu_p5_vs_p5.json
echo "p5 vs p5 exit $?" > $K/exit_codes.txt
python runs/s2/W2/check_p5.py $K/p5r1/p5_ticker_muon_c8_hf_s1 $K/s2r/s2_ticker_muon_c8_fp32_rtn_hf_s1 > $K/gpu_p5_vs_s2.json
echo "p5 vs s2 exit $?" >> $K/exit_codes.txt
cat $K/exit_codes.txt
rm -f $K/*/*.pt
pack

for s in 1 2 3; do
    rl a2b_s$s $BUDGET_A_H --arm float --seed $s --save && mv $OUT/s2_float_muon_vllm_s${s}_lr4e-5.pt $PT/
    pack
done

for s in 1 2 3; do
    w=$PT/s2_float_muon_vllm_s${s}_lr4e-5.pt
    [ -f $w ] || { echo "no weights for seed $s: rounding skipped" | tee -a $OUT/skipped.txt; continue; }
    fits 1500 $BUDGET_A_H || { echo "$(date -u +%H:%M:%S) BUDGET: skipped a2b_round_s$s" | tee -a $OUT/skipped.txt; continue; }
    python s2_gptq_qwen.py --weights $w --out $OUT/a2b_round_s$s.json > $OUT/a2b_round_s$s.log 2>&1
    echo "$(date -u +%H:%M:%S) done a2b_round_s$s (exit $?)"
    pack
done
echo "ALL DONE"
