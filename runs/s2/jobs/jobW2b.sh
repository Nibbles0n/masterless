# Wave 2, runtime B: the GPTQ start in the final format (a measurement before any RL), then (c2) ticker and
# (d2) fp32 master copy from it, seeds 1-3, interleaved. Packs to /content/W2B.tar.gz after each step.
source /content/ml/runs/s2/jobs/w2_common.sh
pack() { tar czf /content/W2B.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2; }

# GPU repeatability (added 21:30 UTC after runtime A's check: p5_rl.py vs s2_rl.py --scales fp32 matched at step 1's
# loss but not after; the CPU check was bit for bit). Does p5_rl.py repeat ITSELF on this GPU? Then s2 vs p5 again.
C="--arm ticker --opt muon --gen hf --questions 4 --answers 4 --max-new-tokens 64 --steps 3 --no-eval --fake-reward --muon-lr 4e-5 --save"
K=$OUT/check_b; mkdir -p $K
python p5_rl.py $C --out $K/p5r1 > $K/p5r1.log 2>&1
python p5_rl.py $C --out $K/p5r2 > $K/p5r2.log 2>&1
python s2_rl.py $C --scales fp32 --out $K/s2r > $K/s2r.log 2>&1
python runs/s2/W2/check_p5.py $K/p5r1/p5_ticker_muon_c8_hf_s1 $K/p5r2/p5_ticker_muon_c8_hf_s1 > $K/gpu_p5_vs_p5.json
python runs/s2/W2/check_p5.py $K/p5r1/p5_ticker_muon_c8_hf_s1 $K/s2r/s2_ticker_muon_c8_fp32_rtn_hf_s1 > $K/gpu_p5_vs_s2.json
rm -f $K/*/*.pt
pack

python s2_gptq_qwen.py --baselines --save-start $PT/gptq_start.pt --out $OUT/gptq_start.json > $OUT/gptq_start.log 2>&1 \
    || { tail -30 $OUT/gptq_start.log; pack; exit 2; }
tail -40 $OUT/gptq_start.log | grep -E "^(float|rtn|rtn_f8|gptq_f8) |share_" 
# if the projection onto the format's own rule changes more than 1% of codes, measure what it costs
python -c "import json,sys; sys.exit(0 if json.load(open('$OUT/gptq_start.json'))['share_codes_changed_by_projection'] > 0.01 else 1)" \
    && python s2_gptq_qwen.py --no-project --no-float --out $OUT/gptq_start_noproject.json > $OUT/gptq_start_noproject.log 2>&1
pack

for s in 1 2 3; do
    rl c2_s$s --arm ticker --seed $s --start gptq --start-file $PT/gptq_start.pt
    pack
    rl d2_s$s --arm copy4 --seed $s --start gptq --start-file $PT/gptq_start.pt
    pack
done
echo "ALL DONE"
