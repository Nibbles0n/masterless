# Shared by the wave 1 jobs. Runs on the Colab VM in /content/ml.
set -u
cd /content/ml
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__)"
python - <<'PY'
import s2_gpt2 as S
for n in ("fineweb_train_000001.bin", "fineweb_val_000000.bin"):
    S.load_shard(n)
S.fetch(S.GPT2_URL, "gpt2.safetensors")
print("data ready")
PY
run() {  # run OUTDIR NAME args...: one training run, its stdout in OUTDIR/NAME.log
    local out=$1 name=$2; shift 2
    mkdir -p "$out"
    python s2_gpt2.py --deterministic --out "$out" "$@" > "$out/$name.log" 2>&1
    echo "$(date -u +%H:%M:%S) done $name: $(tail -1 "$out/$name.log")"
}
gate() {  # gate OUTDIR: s2_gpt2.py and p1_paper_gpt2.py agree (within 0.0005) on q4_t8_m8 at P3's setup on this GPU
    local out=$1
    run "$out" gate_t8 --arm q4_t8_m8 --muon-lr 0.001 --steps 305
    mkdir -p "$out/p1script"
    python p1_paper_gpt2.py --deterministic --out "$out/p1script" --arm q4_t8_m8 --muon-lr 0.001 --steps 305 \
        > "$out/p1script/gate_p1.log" 2>&1
    python - "$out" <<'PY'
import json, sys
out = sys.argv[1]
a = json.load(open(f"{out}/q4_t8_m8_lr0.001_s1.json"))
b = json.load(open(f"{out}/p1script/q4_t8_m8_lr0.001_s1.json"))
d = a["final_val_ce"] - b["final_val_ce"]
print(f"GATE s2 {a['final_val_ce']:.5f} p1 {b['final_val_ce']:.5f} diff {d:+.5f}; vs P3 A100 3.31670: "
      f"{a['final_val_ce'] - 3.31670:+.5f}; gpu {a['gpu']}, torch {a['torch']}, violations {a['carry_violations']}")
ok = abs(d) <= 0.0005
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 3)
PY
}

