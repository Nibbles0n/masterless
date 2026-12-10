# W1e, second job on the same A100 (STAGE2_PLAN.md change log, 2026-12-03 ~19:10): random-rounding ECO-Muon with
# s2e_gpt2.py. Tune 1e-4, pick against the logged losses of the first job's tuning, run seeds 1-3 at P1 length, then
# wait for the first job (W1e) to end and pack everything into /content/W1e2.tar.gz.
set -u
cd /content/ml
OUT=/content/ml/runs/s2/W1e
run() {  # run DIR NAME args...
    local d=$1 name=$2; shift 2
    python s2e_gpt2.py --deterministic --out $d "$@" > $d/$name.log 2>&1
    echo "$(date -u +%H:%M:%S) done $name: $(tail -1 $d/$name.log)"
}
run $OUT/tune eco_muon_q4_0.0001 --arm eco_muon_q4 --muon-lr 0.0001 --steps 305 --ns-dtype fp32
LR=$(python - "$OUT/tune" <<'PY'
import json, math, sys
d = sys.argv[1]
v = {}
for lr in ("0.0001", "0.0003", "0.001", "0.003"):
    ev = [json.loads(l) for l in open(f"{d}/eco_muon_q4_lr{float(lr):g}_s1.jsonl") if '"val_ce"' in l]
    v[lr] = ev[-1]["val_ce"] if ev and ev[-1]["step"] == 305 and math.isfinite(ev[-1]["val_ce"]) else math.inf
best = min(v, key=v.get)
print(f"PICK eco_muon_q4 (final losses from the logs) {v} -> {best}", file=sys.stderr)
print(best)
PY
)
echo "TUNED eco_muon_q4 $LR" | tee -a $OUT/tuned.txt
for s in 1 2 3; do
    run $OUT sr_s$s --arm eco_muon_q4 --muon-lr $LR --steps 3050 --seed $s --ns-dtype fp32 &
done
wait
for i in $(seq 1 360); do [ -f /content/W1e.exit ] && break; sleep 30; done
echo "first job exit file: $(cat /content/W1e.exit 2>/dev/null || echo missing after 3 h)"
cp /content/W1e.log $OUT/job1.log 2>/dev/null
tar czf /content/W1e2.tar.gz -C /content/ml/runs/s2 W1e
n=$(ls $OUT/*_s[123].json | wc -l)
echo "ALL DONE, $n long result files"
