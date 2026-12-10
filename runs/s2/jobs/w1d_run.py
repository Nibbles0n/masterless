"""W1d helper: `python w1d_run.py --deterministic --out OUT --bits B --seed S` runs the chosen setting (W1D_ARMS.json)
with FP8 scales at P1 length through s2b_gpt2.py."""
import json, os, sys
a = sys.argv[1:]
b, s, out = a[a.index("--bits") + 1], a[a.index("--seed") + 1], a[a.index("--out") + 1]
arm = json.load(open("/content/ml/W1D_ARMS.json"))[b] + "_f8"
cmd = [sys.executable, "/content/ml/s2b_gpt2.py", "--deterministic", "--out", out, "--arm", arm, "--muon-lr", "0.001",
       "--seed", s, "--steps", "3050"]
print("RUN", " ".join(cmd), flush=True)
os.execv(sys.executable, cmd)
