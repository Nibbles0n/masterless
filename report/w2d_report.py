"""Wave 2d visual report: python report/w2d_report.py  ->  report/w2d_result.html
A copy of report/w2b_report.py for Wave 2d. Reads runs/s2/W2d/w2d_summary.json (from report/w2d_analysis.py), the
Wave 2d and Wave 2b run JSONs and P5's run JSONs; fills report/w2d_template.html."""
import json

W, W2B, P5 = "runs/s2/W2d", "runs/s2/W2b", "runs/paper/P5"
S = json.load(open(f"{W}/w2d_summary.json"))
A, L = S["arms"], S["lines"]


def train(path):
    return json.load(open(path))["train"]


def roll(v, k=10):
    return [round(sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]), 5) for i in range(len(v))]


def mean_curves(paths, key, scale=1.0):
    ts = [train(p) for p in paths]
    return roll([scale * sum((t[i][key] or 0) for t in ts) / len(ts) for i in range(len(ts[0]))])


S3 = (1, 2, 3)
f = {"a2b": [f"{W2B}/s2_float_muon_vllm_s{s}_lr4e-5.json" for s in S3],
     "c2d": [f"{W}/s2h_ticker_muon_c8_fp8_gptq_vllm_s{s}_lr4e-5.json" for s in S3],
     "d2d": [f"{W}/s2h_copy4_muon_fp8_gptq_vllm_s{s}_lr4e-5.json" for s in S3],
     "e2d": [f"{W}/s2_copy4_muon_fp8_rtn_vllm_s{s}_lr4e-5.json" for s in S3],
     "c2b": [f"{W2B}/s2_ticker_muon_c8_fp8_gptq_vllm_s1_lr4e-5.json"],
     "d2b": [f"{W2B}/s2_copy4_muon_fp8_gptq_vllm_s1_lr4e-5.json"],
     "P5c": [f"{P5}/p5_ticker_muon_c8_vllm_s{s}_lr4e-5.json" for s in S3],
     "P5d": [f"{P5}/p5_copy4_muon_vllm_s{s}_lr4e-5.json" for s in S3]}


def ln(name, key, thr):
    return [name, L[key]["diff"], L[key]["se"], thr, L[key]["pass_"]]


D = dict(
    rows=[["16-bit RL", "P5 (a) + Wave 2b (a2b), 6 seeds", A["ref16"]["seeds"], "--s1", 54.66],
          ["16-bit RL, then GPTQ", "Wave 2b (a2b-GPTQ)", A["a2bgptq"]["seeds"], "--s1", None],
          ["Ticker", "Wave 2d (c2d), GPTQ start", A["c2d"]["seeds"], "--s2", 51.71],
          ["Ticker", "Wave 2b (c2b), GPTQ start, frozen", A["c2b"]["seeds"], "--s2", 51.71],
          ["Ticker", "P5 (c), nearest start", A["P5c"]["seeds"], "--s2", 48.14],
          ["fp32 master copy", "Wave 2d (d2d), GPTQ start", A["d2d"]["seeds"], "--s3", 51.71],
          ["fp32 master copy", "Wave 2b (d2b), GPTQ start, frozen", A["d2b"]["seeds"], "--s3", 51.71],
          ["fp32 master copy", "P5 (d), nearest start", A["P5d"]["seeds"], "--s3", 48.14],
          ["Standard QAT", "Wave 2d (e2d), master = original weights", A["e2d"]["seeds"], "--s4", 46.32]],
    barA=round(A["a2bgptq"]["mean"] - 2, 2),
    lines=[ln("W2d-A: ticker − (16-bit, then GPTQ)", "W2d-A", -2), ln("W2d-A+ (stretch)", "W2d-A+", 0),
           ln("W2d-B: ticker − fp32 master copy", "W2d-B", -3), ln("W2d-C: ticker − 16-bit RL", "W2d-C", -4),
           ln("W2d-D: ticker − standard QAT", "W2d-D", 0)],
    reward={k: mean_curves(f[k], "reward") for k in ("a2b", "c2d", "d2d", "e2d")},
    changed={k: mean_curves(v, "changed", 1e6) for k, v in f.items() if k != "a2b"},
)
html = open("report/w2d_template.html").read().replace("/*DATA*/null", json.dumps(D, separators=(",", ":")))
for k, v in dict(c2d=A["c2d"]["mean"], c2dse=A["c2d"]["se"], A=L["W2d-A"]["diff"], Ase=L["W2d-A"]["se"],
                 C=L["W2d-C"]["diff"], Cse=L["W2d-C"]["se"], D=L["W2d-D"]["diff"], Dse=L["W2d-D"]["se"]).items():
    html = html.replace("{{" + k + "}}", f"{v:.2f}".replace("-", "−"))
open("report/w2d_result.html", "w").write(html)
print("wrote report/w2d_result.html", len(html))
