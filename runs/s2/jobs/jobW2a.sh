# Wave 2, runtime A: the check, then (a2) 16-bit RL seeds 1-3 with weights saved, the gate W2-G, then (a2)'s
# weights rounded to 4 bits in the final format (nearest and GPTQ). Packs to /content/W2A.tar.gz after each step.
source /content/ml/runs/s2/jobs/w2_common.sh
pack() { tar czf /content/W2A.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2; }

# Check on the real model (supplements the CPU check): p5_rl.py and s2_rl.py --scales fp32, ticker, 3 short steps
C="--arm ticker --opt muon --gen hf --questions 4 --answers 4 --max-new-tokens 64 --steps 3 --no-eval --fake-reward --muon-lr 4e-5 --save"
mkdir -p $OUT/check
python p5_rl.py $C --out $OUT/check/p5 > $OUT/check/p5.log 2>&1
python s2_rl.py $C --scales fp32 --out $OUT/check/s2 > $OUT/check/s2.log 2>&1
python runs/s2/W2/check_p5.py $OUT/check/p5/p5_ticker_muon_c8_hf_s1 $OUT/check/s2/s2_ticker_muon_c8_fp32_rtn_hf_s1 \
    | tee $OUT/check/gpu_check.json || {
    python p5_rl.py $C --out $OUT/check/p5b > $OUT/check/p5b.log 2>&1  # is p5_rl.py itself repeatable here?
    python runs/s2/W2/check_p5.py $OUT/check/p5/p5_ticker_muon_c8_hf_s1 $OUT/check/p5b/p5_ticker_muon_c8_hf_s1 \
        | tee $OUT/check/gpu_p5_vs_p5.json; }
rm -f $OUT/check/*/*.pt
pack

for s in 1 2 3; do
    rl a2_s$s --arm float --seed $s --save
    mv $OUT/s2_float_muon_vllm_s${s}_lr4e-5.pt $PT/
    pack
done

# Gate W2-G: (a2)'s mean over seeds within 2 points of P5's (a), 72.302% (0.72934, 0.71114, 0.72858)
python - $OUT <<'PY' | tee $OUT/gate.txt
import json, sys
v = [json.load(open(f"{sys.argv[1]}/s2_float_muon_vllm_s{s}_lr4e-5.json"))["acc_end"] for s in (1, 2, 3)]
m = sum(v) / 3
ok = abs(m - 0.72302) <= 0.02
print(f"GATE W2-G a2 {v} mean {m:.5f} vs P5 (a) 0.72302: {m - 0.72302:+.5f} -> {'PASS' if ok else 'FAIL'}")
PY
grep -q PASS $OUT/gate.txt || { echo "W2-G failed: stop before using (a2)"; pack; exit 3; }

for s in 1 2 3; do
    python s2_gptq_qwen.py --weights $PT/s2_float_muon_vllm_s${s}_lr4e-5.pt --out $OUT/a2_round_s$s.json \
        > $OUT/a2_round_s$s.log 2>&1
    echo "$(date -u +%H:%M:%S) done a2_round_s$s (exit $?)"
    pack
done
echo "ALL DONE"
