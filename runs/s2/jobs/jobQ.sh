# Wave 1 queue job: two lanes on one GPU. Lane n runs /content/ml/Q<n>.0, then Q<n>.1, ... while such files exist
# (later lists can be uploaded while the job runs). List line: OUTDIR NAME SCRIPT ARGS..., or "PICK" (see below).
source /content/ml/common.sh
JOB=${1:?job name}
runq() {  # runq OUTDIR NAME SCRIPT args...
    local out=/content/ml/runs/s2/$1 name=$2 script=$3; shift 3
    mkdir -p "$out"
    python "$script" --deterministic --out "$out" "$@" > "$out/$name.log" 2>&1
    echo "$(date -u +%H:%M:%S) done $name: $(tail -1 "$out/$name.log")"
}
pick() {  # W1b: the better of eco_adamw_q4_rtn at 3e-4 and 1e-3 (10M tokens, this GPU) -> /content/ml/RTN_LR
    python - <<'PY'
import json
d = "/content/ml/runs/s2/W1b/tune_a100/"
v = {}
for lr in ("0.0003", "0.001"):
    try:
        v[lr] = json.load(open(f"{d}eco_adamw_q4_rtn_lr{lr}_s1.json"))["final_val_ce"]
    except Exception as e:
        print("PICK missing", lr, e)
best = min(v, key=v.get) if v else "0.0003"
print("PICK", v, "->", best)
open("/content/ml/RTN_LR", "w").write(best)
PY
}
lane() {
    local n=$1 i=0
    while [ -f "/content/ml/Q$n.$i" ]; do
        while read -r out name script args; do
            [ -z "$out" ] && continue
            if [ "$out" = PICK ]; then pick; continue; fi
            args=${args//@RTN_LR@/$(cat /content/ml/RTN_LR 2>/dev/null || echo 0.0003)}
            runq "$out" "$name" "$script" $args
        done < "/content/ml/Q$n.$i"
        i=$((i + 1))
        tar czf /content/$JOB.tar.gz -C /content/ml/runs s2
    done
}
lane 1 &
lane 2 &
wait
tar czf /content/$JOB.tar.gz -C /content/ml/runs s2
echo ALL DONE
