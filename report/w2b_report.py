"""Wave 2b visual report: python report/w2b_report.py  ->  report/w2b_result.html
Reads runs/s2/W2b/w2b_summary.json (from report/w2b_analysis.py), the Wave 2b run JSONs and P5's run JSONs."""
import json

W, P5 = "runs/s2/W2b", "runs/paper/P5"
S = json.load(open(f"{W}/w2b_summary.json"))
A = S["arms"]


def train(path):
    return json.load(open(path))["train"]


def roll(v, k=10):
    return [round(sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]), 5) for i in range(len(v))]


def mean_curves(paths, key, scale=1.0):
    ts = [train(p) for p in paths]
    return roll([scale * sum(t[i][key] for t in ts) / len(ts) for i in range(len(ts[0]))])


f = {"a2b": [f"{W}/s2_float_muon_vllm_s{s}_lr4e-5.json" for s in (1, 2, 3)],
     "c2b": [f"{W}/s2_ticker_muon_c8_fp8_gptq_vllm_s1_lr4e-5.json"],
     "d2b": [f"{W}/s2_copy4_muon_fp8_gptq_vllm_s1_lr4e-5.json"],
     "P5c": [f"{P5}/p5_ticker_muon_c8_vllm_s{s}_lr4e-5.json" for s in (1, 2, 3)],
     "P5d": [f"{P5}/p5_copy4_muon_vllm_s{s}_lr4e-5.json" for s in (1, 2, 3)]}
D = dict(
    rows=[["16-bit RL", "P5 (a)", A["P5a"]["seeds"], "--s1", 54.66],
          ["16-bit RL", "Wave 2b (a2b)", A["a2b"]["seeds"], "--s1", 54.66],
          ["(a2b) rounded to 4 bits", "GPTQ", A["a2bgptq"]["seeds"], "--s1", None],
          ["(a2b) rounded to 4 bits", "nearest", A["a2brtn"]["seeds"], "--s1", None],
          ["Ticker", "P5 (c), nearest start", A["P5c"]["seeds"], "--s2", 48.14],
          ["Ticker", "Wave 2b (c2b), GPTQ start", A["c2b"]["seeds"], "--s2", 51.71],
          ["fp32 master copy", "P5 (d), nearest start", A["P5d"]["seeds"], "--s3", 48.14],
          ["fp32 master copy", "Wave 2b (d2b), GPTQ start", A["d2b"]["seeds"], "--s3", 51.71]],
    barA=round(A["a2bgptq"]["mean"] - 2, 2),
    reward={k: mean_curves(v, "reward") for k, v in f.items()},
    changed={k: mean_curves(v[:1], "changed", 1e6) for k, v in f.items() if k != "a2b"},
)
L = S["lines"]
html = open("report/w2b_template.html").read().replace("/*DATA*/null", json.dumps(D, separators=(",", ":")))
for k, v in dict(A=L["W2b-A"]["diff"], C=L["W2b-C"]["diff"], a2b=A["a2b"]["mean"], a2bse=A["a2b"]["se"],
                 vsP5=S["measured"]["a2b_vs_P5a"]["diff"], vsP5se=S["measured"]["a2b_vs_P5a"]["se"]).items():
    html = html.replace("{{" + k + "}}", f"{v:.2f}".replace("-", "−"))
open("report/w2b_result.html", "w").write(html)
print("wrote report/w2b_result.html", len(html))
