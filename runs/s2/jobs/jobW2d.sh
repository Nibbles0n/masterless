# Wave 2d (STAGE2_PLAN.md, Wave 2d), one A100. A copy of jobW2c.sh: gate W2d-G (versions, the GPTQ start with its
# corrected values, a 10-step smoke test of (c2d) and (d2d)), then (c2d) ticker and (d2d) fp32 master copy from the
# GPTQ start (s2h_rl.py, leftover trimmed, the ticker's carry in its full range) and (e2d) standard QAT from the
# original weights (s2_rl.py --start rtn), seeds 1-3, in the order c2d s1, d2d s1, e2d s1, then seeds 2 and 3. A budget
# guard skips runs that would end past the cap (e2d s3 first, being last). (c2d) and (d2d) runs stop at step 5 if
# almost nothing changes (--tripwire5, a tenth of P5's own arm at step 5). Packs to /content/W2D.tar.gz after each step
# (no .pt). Exits 3 if the gate fails (nothing else runs).
source /content/ml/runs/s2/jobs/w2d_common.sh
LO="--leftover trim"
TW_C=0.000147955   # a tenth of P5 (c)'s share changed at step 5 (seed 1)
TW_D=0.0000383214  # a tenth of P5 (d)'s
pack() { tar czf /content/W2D.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2d; }
pip freeze > $OUT/pip_freeze.txt
python runs/s2/jobs/w2b_versions.py > $OUT/gate_versions.json; vok=$?

# Gate, part 1: versions and the GPTQ start (682 / 1,319 again); the start file holds 4-bit and corrected values.
# s2g_gptq_qwen.py is Wave 2c's, unchanged (its share_trimmed_ticker uses Wave 2c's cap; s2h_rl.py logs Wave 2d's).
python s2g_gptq_qwen.py --save-start $PT/gptq_start.pt --out $OUT/gptq_start.json > $OUT/gptq_start.log 2>&1
echo "GPTQ script exit $?"
python runs/s2/jobs/w2d_gate.py start $OUT $vok > $OUT/gate_start.txt; gs=$?
cat $OUT/gate_start.txt
[ $gs = 0 ] || { echo "W2d-G failed (start): stop"; tail -n 30 $OUT/gptq_start.log; pack; exit 3; }
pack

# Gate, part 2: 10 RL steps of (c2d) and (d2d) at the real settings, with the tripwire at step 5
K=$OUT/smoke; mkdir -p $K
SM="--opt muon --gen vllm --questions 32 --muon-lr 4e-5 --steps 10 --no-eval --seed 1 --tag _smoke --out $K"
python s2h_rl.py $SM --arm ticker --start gptq --start-file $PT/gptq_start.pt $LO --tripwire5 $TW_C > $K/c2d.log 2>&1
echo "c2d smoke exit $?" > $K/exit_codes.txt
python s2h_rl.py $SM --arm copy4 --start gptq --start-file $PT/gptq_start.pt $LO --tripwire5 $TW_D > $K/d2d.log 2>&1
echo "d2d smoke exit $?" >> $K/exit_codes.txt
cat $K/exit_codes.txt
python runs/s2/jobs/w2d_gate.py smoke $OUT > $OUT/gate_smoke.txt; gm=$?
cat $OUT/gate_smoke.txt
[ $gm = 0 ] || { echo "W2d-G failed (smoke test): stop"; tail -n 20 $K/c2d.log $K/d2d.log; pack; exit 3; }
echo "GATE W2d-G: PASS" > $OUT/gate.txt
pack

# Full runs. Expected seconds per run (Wave 2b on this GPU: ticker 4,296 s, copy4 3,901 s), with a margin.
G="--start gptq --start-file $PT/gptq_start.pt $LO"
for s in 1 2 3; do
    rl c2d_s$s 4500 s2h_rl.py --arm ticker --seed $s $G --tripwire5 $TW_C; pack
    rl d2d_s$s 4100 s2h_rl.py --arm copy4 --seed $s $G --tripwire5 $TW_D; pack
    rl e2d_s$s 4100 s2_rl.py --arm copy4 --scales fp8 --start rtn --seed $s; pack
done
echo "ALL DONE"
