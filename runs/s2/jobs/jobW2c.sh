# Wave 2c (STAGE2_PLAN.md, Wave 2c), one A100: gate W2c-G (versions, the GPTQ start with its corrected values, a
# 3-step smoke test of (c2c) and (d2c)), then (c2c) ticker and (d2c) fp32 master copy from the GPTQ start
# (s2g_rl.py) and (e2c) standard QAT from the original weights (s2_rl.py --start rtn), seeds 1-3, in the order
# c2c s1, d2c s1, e2c s1, then seeds 2 and 3. A budget guard skips runs that would end past the cap (e2c s3 first,
# being last). Packs to /content/W2C.tar.gz after each step (no .pt). Exits 3 if the gate fails (nothing else runs).
source /content/ml/runs/s2/jobs/w2c_common.sh
# GPTQ leftover for (c2c) and (d2c): "--leftover trim" (none on each block's largest value, each leftover just under
# half a gap, so the block scales cannot change and step 1 does not re-round ~4% of values) or "" (as first planned)
LO="--leftover trim"
pack() { tar czf /content/W2C.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2c; }
pip freeze > $OUT/pip_freeze.txt
python runs/s2/jobs/w2b_versions.py > $OUT/gate_versions.json; vok=$?

# Gate, part 1: versions and the GPTQ start (682 / 1,319 again); the start file holds 4-bit and corrected values
python s2g_gptq_qwen.py --save-start $PT/gptq_start.pt --out $OUT/gptq_start.json > $OUT/gptq_start.log 2>&1
echo "GPTQ script exit $?"
python runs/s2/jobs/w2c_gate.py start $OUT $vok > $OUT/gate_start.txt; gs=$?
cat $OUT/gate_start.txt
[ $gs = 0 ] || { echo "W2c-G failed (start): stop"; tail -30 $OUT/gptq_start.log; pack; exit 3; }
pack

# Gate, part 2: 3 RL steps of (c2c) and (d2c) at the real settings; the share of values changed must be near P5's
K=$OUT/smoke; mkdir -p $K
SM="--opt muon --gen vllm --questions 32 --muon-lr 4e-5 --steps 3 --no-eval --seed 1 --tag _smoke --out $K"
python s2g_rl.py $SM --arm ticker --start gptq --start-file $PT/gptq_start.pt $LO > $K/c2c.log 2>&1
echo "c2c smoke exit $?" > $K/exit_codes.txt
python s2g_rl.py $SM --arm copy4 --start gptq --start-file $PT/gptq_start.pt $LO > $K/d2c.log 2>&1
echo "d2c smoke exit $?" >> $K/exit_codes.txt
cat $K/exit_codes.txt
python runs/s2/jobs/w2c_gate.py smoke $OUT > $OUT/gate_smoke.txt; gm=$?
cat $OUT/gate_smoke.txt
[ $gm = 0 ] || { echo "W2c-G failed (smoke test): stop"; tail -20 $K/c2c.log $K/d2c.log; pack; exit 3; }
echo "GATE W2c-G: PASS" > $OUT/gate.txt
pack

# Full runs. Expected seconds per run (Wave 2b on this GPU: ticker 4,296 s, copy4 3,901 s), with a margin.
G="--start gptq --start-file $PT/gptq_start.pt $LO"
for s in 1 2 3; do
    rl c2c_s$s 4500 s2g_rl.py --arm ticker --seed $s $G; pack
    rl d2c_s$s 4100 s2g_rl.py --arm copy4 --seed $s $G; pack
    rl e2c_s$s 4100 s2_rl.py --arm copy4 --scales fp8 --start rtn --seed $s; pack
done
echo "ALL DONE"
