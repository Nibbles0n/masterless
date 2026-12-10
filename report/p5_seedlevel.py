"""P5 re-analysed with seed-to-seed spread (stage 2, 2026-12-04).

P5's 95% intervals pooled seeds per question and paired question by question, so they count the spread over
exam questions only. Wave 2 showed that a rerun moves 1-3 points between seeds, so here every difference of arm means
gets a seed-level standard error, both unpaired, SE = sqrt(sd_X^2/n_X + sd_Y^2/n_Y), and paired by seed (same seed
number in both arms). Also: the 16-bit reruns of Wave 2 (flash-linear-attention 0.6.1) and Wave 2b (pinned to P5's
0.6.0). Writes runs/s2/P5seed/P5_seedlevel.json.

    python report/p5_seedlevel.py
"""
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    "a_16bit": "runs/paper/P5/p5_float_muon_vllm_s{s}_lr4e-5.json",
    "b_lora_4bit_plus_16bit": "runs/paper/P5/p5_lora4_adamw_vllm_s{s}_lr4e-5.json",
    "c_ticker_rtn_start": "runs/paper/P5/p5_ticker_muon_c8_vllm_s{s}_lr4e-5.json",
    "d_fp32_master_rtn_start": "runs/paper/P5/p5_copy4_muon_vllm_s{s}_lr4e-5.json",
    "a2_16bit_fla061": "runs/s2/W2/s2_float_muon_vllm_s{s}_lr4e-5.json",
    "a2b_16bit_fla060": "runs/s2/W2b/s2_float_muon_vllm_s{s}_lr4e-5.json",
}


def load(arm):
    out = {}
    for s in (1, 2, 3):
        p = os.path.join(ROOT, SOURCES[arm].format(s=s))
        if os.path.exists(p):
            r = json.load(open(p))
            out[s] = dict(acc=100 * r["evals"][-1]["acc"], fla=r.get("fla"))
    return out


def stats(v):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n > 1 else float("nan")
    return m, sd, n


def diff(x, y):
    mx, sx, nx = stats([r["acc"] for r in x.values()])
    my, sy, ny = stats([r["acc"] for r in y.values()])
    d = mx - my
    se = math.sqrt(sx ** 2 / nx + sy ** 2 / ny)
    common = sorted(set(x) & set(y))
    pd = [x[s]["acc"] - y[s]["acc"] for s in common]
    pm, psd, pn = stats(pd)
    return dict(diff=round(d, 2), se_unpaired=round(se, 2), lower_2se=round(d - 2 * se, 2),
                per_seed=[round(v, 2) for v in pd], se_paired=round(psd / math.sqrt(pn), 2),
                lower_2se_paired=round(pm - 2 * psd / math.sqrt(pn), 2))


def main():
    arms = {a: load(a) for a in SOURCES}
    res = {"arms": {}, "diffs": {}}
    for a, v in arms.items():
        if v:
            m, sd, n = stats([r["acc"] for r in v.values()])
            res["arms"][a] = dict(per_seed={s: round(r["acc"], 2) for s, r in v.items()}, mean=round(m, 2),
                                  sd=round(sd, 2), n=n, fla=sorted({str(r["fla"]) for r in v.values()}))
    pairs = [("c_ticker_rtn_start", "a_16bit"), ("c_ticker_rtn_start", "d_fp32_master_rtn_start"),
             ("b_lora_4bit_plus_16bit", "c_ticker_rtn_start"), ("a2_16bit_fla061", "a_16bit"),
             ("a2b_16bit_fla060", "a_16bit"), ("a2b_16bit_fla060", "a2_16bit_fla061")]
    for x, y in pairs:
        if arms[x] and arms[y]:
            res["diffs"][f"{x} - {y}"] = diff(arms[x], arms[y])
    out = os.path.join(ROOT, "runs/s2/P5seed")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "P5_seedlevel.json"), "w"), indent=1)
    for a, v in res["arms"].items():
        print(f"{a:28s} {v['per_seed']}  mean {v['mean']:.2f}  sd {v['sd']:.2f}  fla {v['fla']}")
    for k, v in res["diffs"].items():
        print(f"{k:55s} {v['diff']:+.2f} ± {v['se_unpaired']:.2f} (unpaired; mean-2SE {v['lower_2se']:+.2f})  "
              f"per seed {v['per_seed']} ± {v['se_paired']:.2f} paired (mean-2SE {v['lower_2se_paired']:+.2f})")


if __name__ == "__main__":
    main()
