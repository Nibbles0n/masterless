"""Wave 2b after the early stop (2026-12-04): only seed 1 of (c2b) and (d2b) exists, so the seed-level rule of
report/w2b_analysis.py has no standard error for them. This prints, for each registered line, the seed-1 difference
and P5's question-paired 95% interval (1.96 x paired SE over the 1,319 exam questions, seed 1 against seed 1, or
against every seed of the reference pooled per question), plus the per-step share of 4-bit values changed.

    python report/w2b_seed1.py   ->  runs/s2/W2b/w2b_seed1.json
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, P5 = os.path.join(ROOT, "runs/s2/W2b"), os.path.join(ROOT, "runs/paper/P5")


def correct(path, which=-1):
    return [int(c) for c in json.load(open(path))["evals"][which]["correct"]]


def rounded(path):
    r = json.load(open(path))
    e = r.get("gptq_f8") or r.get("gptq")
    return [int(c) for c in e["correct"]]


def paired(x, ys):
    """x: one 0/1 list; ys: lists pooled per question (mean over them). Mean difference and 95% interval, in points."""
    y = [sum(v) / len(v) for v in zip(*ys)]
    d = [a - b for a, b in zip(x, y)]
    n = len(d)
    m = sum(d) / n
    se = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n)
    return dict(diff=round(100 * m, 2), lo=round(100 * (m - 1.96 * se), 2), hi=round(100 * (m + 1.96 * se), 2))


def main():
    c = correct(f"{W}/s2_ticker_muon_c8_fp8_gptq_vllm_s1_lr4e-5.json")
    d = correct(f"{W}/s2_copy4_muon_fp8_gptq_vllm_s1_lr4e-5.json")
    agptq = [rounded(f"{W}/a2b_round_s{s}.json") for s in (1, 2, 3)]
    ref16 = [correct(f"{P5}/p5_float_muon_vllm_s{s}_lr4e-5.json") for s in (1, 2, 3)] + \
            [correct(f"{W}/s2_float_muon_vllm_s{s}_lr4e-5.json") for s in (1, 2, 3)]
    out = {
        "W2b-A (c2b s1 - a2b-GPTQ seeds 1-3 pooled), line above -2": paired(c, agptq),
        "W2b-A same, seed 1 vs seed 1": paired(c, agptq[:1]),
        "W2b-B (c2b s1 - d2b s1), line above -3": paired(c, [d]),
        "W2b-C (c2b s1 - 16-bit RL, 6 seeds pooled), line above -4": paired(c, ref16),
    }
    for arm, f in (("c2b", "s2_ticker_muon_c8_fp8_gptq_vllm_s1_lr4e-5.json"),
                   ("d2b", "s2_copy4_muon_fp8_gptq_vllm_s1_lr4e-5.json"),
                   ("P5 ticker", "../../paper/P5/p5_ticker_muon_c8_vllm_s1_lr4e-5.json"),
                   ("P5 fp32 master", "../../paper/P5/p5_copy4_muon_vllm_s1_lr4e-5.json")):
        r = json.load(open(os.path.join(W, f)))
        ch = [t["changed"] for t in r["train"] if t.get("changed") is not None]
        rw = [t["reward"] for t in r["train"]]
        out[f"{arm}: changed per step (step 1, mean, step 200); reward first 20 / last 20"] = dict(
            step1=ch[0], mean=sum(ch) / len(ch), step200=ch[-1],
            reward_first20=round(sum(rw[:20]) / 20, 4), reward_last20=round(sum(rw[-20:]) / 20, 4),
            exam=[e["acc"] for e in r["evals"]])
    json.dump(out, open(f"{W}/w2b_seed1.json", "w"), indent=1)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
