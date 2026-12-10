"""W3u analysis (STAGE2_PLAN.md, W3u): pass lines, the new step breakdown, drafting, the other arms' memory, the
Newton-Schulz timing, and what the 9 Wave 3 runs would cost now. Reads runs/s3/W3u/ (A or A16, B, C*, D*,
ns_time.json, cpu_check.json, job_events.txt) and runs/s3/W3t/w3t_summary.json; writes runs/s3/W3u/w3u_summary.json.
Usage: python report/w3u_analysis.py [UNITS_PER_HOUR]"""
import glob
import json
import math
import os
import re
import sys

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "runs", "s3", "W3u")
W3T = json.load(open(os.path.join(H, "..", "runs", "s3", "W3t", "w3t_summary.json")))
rate = float(sys.argv[1]) if len(sys.argv) > 1 else 11.1


def run(name):
    """(summary or None, oom record or None, log tail) of one run folder."""
    d = os.path.join(D, name)
    if not os.path.isdir(d):
        return None
    s = [f for f in glob.glob(os.path.join(d, "s3c_*.json")) if not f.endswith(("_profile.json", "_oom.json"))]
    o = glob.glob(os.path.join(d, "s3c_*_oom.json"))
    lg = os.path.join(D, name + ".log")
    tail = open(lg).read().strip().splitlines()[-1][:400] if os.path.exists(lg) else None
    return dict(summ=json.load(open(s[0])) if s else None, oom=json.load(open(o[0])) if o else None, tail=tail)


def steps(summ, lo, hi):
    return [r for r in summ["train"] if lo <= r["step"] <= hi and not r.get("profiled")]


def avg(rs, k):
    return sum(r[k] for r in rs) / len(rs)


out = dict(units_per_hour=rate)
a_name = "A16" if run("A16") and run("A16")["summ"] else "A"
A = run(a_name)
B = run("B")
out["A_run"] = a_name
cpu = json.load(open(os.path.join(D, "cpu_check.json")))

lines = {"W3u-E": dict(ok=cpu["W3u_E_a_cache_bits_equal"],
                       measured="ticker, copy4, float: hashes, step numbers and weights "
                                + ("all bit for bit equal" if cpu["W3u_E_a_cache_bits_equal"] else "differ"))}
if A and A["summ"]:
    sa = A["summ"]
    ra = sa["train"]
    lines["W3u-R"] = dict(ok=len(ra) == 7 and all(math.isfinite(r["loss"]) for r in ra)
                          and sa.get("carry_violations") == 0 and sa.get("fused_g_equal") is True,
                          measured=f"{len(ra)} steps, carry violations {sa.get('carry_violations')}, "
                                   f"one g per fused group: {sa.get('fused_g_equal')}")
    t = steps(sa, 2, 6)
    per_k = 1000 * sum(r["train_s"] for r in t) / sum(r["train_tokens"] for r in t)
    w3t_per_k = 1000 * W3T["breakdown"]["train_s"] / W3T["breakdown"]["train_tokens"]
    lines["W3u-T"] = dict(ok=per_k <= 0.75 * w3t_per_k, measured=f"{per_k:.3f} s per 1,000 tokens "
                                                                 f"({per_k / w3t_per_k:.2f} × W3t's {w3t_per_k:.3f})")
    out["A"] = dict(step_s=avg(t, "step_s"), gen_s=avg(t, "gen_s"), train_s=avg(t, "train_s"),
                    opt_sync_s=avg(t, "opt_sync_s"), refresh_s=avg(t, "refresh_s"), train_tokens=avg(t, "train_tokens"),
                    train_s_per_1k=per_k, w3t_train_s_per_1k=w3t_per_k, micro_batches=avg(t, "micro_batches"),
                    pad_share=sum(r["pad_tokens"] for r in t) / sum(r["pad_tokens"] + r["train_tokens"] for r in t),
                    mean_len=avg(t, "mean_len"), truncated=avg(t, "truncated"), reward=avg(t, "reward"),
                    gen_tok_per_s=sum(256 * r["mean_len"] for r in t) / sum(r["gen_s"] for r in t),
                    warmup_s=sa.get("warmup_s"), micro_tokens=sa.get("micro_tokens"), peak_mem_gb=sa.get("peak_mem_gb"),
                    setup_peak_mem_gb=sa.get("setup_peak_mem_gb"), start_gen_check=sa.get("start_gen_check"),
                    per_step=[{k: r.get(k) for k in ("step", "step_s", "gen_s", "train_s", "opt_sync_s", "train_tokens",
                                                     "pad_tokens", "micro_batches", "changed", "prob_gap_mean",
                                                     "reward", "mean_len", "mem_gb")} for r in ra])
gaps = []
for nm, R in (("A", A), ("B", B)):
    if R and R["summ"]:
        gaps += [(nm, r["step"], r.get("prob_gap_mean")) for r in R["summ"]["train"]]
if gaps:
    lines["W3u-G"] = dict(ok=all(g is not None and g <= 0.01 for _, _, g in gaps),
                          measured=f"largest {max((g or 0) for _, _, g in gaps):.5f} over {len(gaps)} steps of A and B"
                                   + ("" if B and B["summ"] else " (B did not run)"))
if B and B["summ"] and A and A["summ"]:
    tb, ta = steps(B["summ"], 2, 4), steps(A["summ"], 2, 4)
    sp = lambda rs: sum(256 * r["mean_len"] for r in rs) / sum(r["gen_s"] for r in rs)  # noqa: E731
    ratio = sp(tb) / sp(ta)
    lines["W3u-S"] = dict(ok=ratio >= 1.25, measured=f"{ratio:.2f} × ({sp(tb):,.0f} vs {sp(ta):,.0f} tokens/s)")
    out["B"] = dict(gen_tok_per_s=sp(tb), A_same_steps_tok_per_s=sp(ta), ratio=ratio,
                    gen_s=avg(tb, "gen_s"), mean_len=avg(tb, "mean_len"),
                    accept_len=B["summ"].get("spec_accept_len"),
                    per_step=[{k: r.get(k) for k in ("step", "gen_s", "mean_len", "prob_gap_mean", "spec_accept_len",
                                                      "spec_accept_rate", "reward", "step_s", "mem_gb")}
                              for r in B["summ"]["train"]],
                    peak_mem_gb=B["summ"].get("peak_mem_gb"))
elif B is not None:
    lines["W3u-S"] = dict(ok=False, measured="B did not finish: " + str(B["tail"]))
out["lines"] = lines

mem = {}
for nm in ("C", "C_nc", "C_nc25", "D", "D25"):
    R = run(nm)
    if R is None:
        continue
    if R["summ"]:
        s = R["summ"]
        mem[nm] = dict(fits=True, peak_mem_gb=s.get("peak_mem_gb"), setup_peak_mem_gb=s.get("setup_peak_mem_gb"),
                       step_mem_gb=[r.get("mem_gb") for r in s["train"]], train_s=[r.get("train_s") for r in s["train"]],
                       opt_sync_s=[r.get("opt_sync_s") for r in s["train"]], weight_cache=s.get("weight_cache"),
                       state_bytes_held_end=s.get("state_bytes_held_end"))
    elif R["oom"]:
        o = R["oom"]
        mem[nm] = dict(fits=False, stage=o["stage"], alloc_gb=o.get("alloc_gb"), max_alloc_gb=o.get("max_alloc_gb"),
                       reserved_gb=o.get("reserved_gb"), error=o["error"][:300])
    else:
        mem[nm] = dict(fits=None, tail=R["tail"])
out["memory"] = mem
nsf = os.path.join(D, "ns_time.json")
out["ns"] = json.load(open(nsf)) if os.path.exists(nsf) else None

# profile of A's step 7, sorted as report/w3t_analysis.py
NOT = re.compile(r"^(aten::|_C::|vllm::|cudnn|Command Buffer Full|Lazy Function Loading|Activity Buffer Request|"
                 r"Buffer Flush|Memcpy|Memset)|Function(Backward)?$|^autograd::")
KINDS = [("sampling and output", r"sampl|topk|top_k|argmax|exponential|gumbel|multinomial|logsumexp|log_softmax|"
                                 r"cross_entropy|penalt"),
         ("linear attention", r"gated_delta|delta_rule|DeltaRule|fused_recurrent|chunk_|causal_conv|conv1d|l2norm|"
                              r"solve_tril|wy_|kkt|gdn|chunk_local|merge_16x16|recompute_w_u|fwd_h|bwd_dh|bwd_dqkwg|"
                              r"bwd_dv"),
         ("attention", r"flash|fmha|paged_attention|reshape_and_cache|rotary|rope"),
         ("matmul", r"gemm|gemv|marlin|Marlin|cutlass|cublas|nvjet|xmma|sm\d+_|splitk")]


def kinds(top):
    o = {}
    for n, _, ms in top:
        if NOT.search(n):
            continue
        k = next((k for k, rx in KINDS if re.search(rx, n)), "other (small ops)")
        o[k] = o.get(k, 0.0) + ms / 1e3
    return {k: round(v, 3) for k, v in sorted(o.items(), key=lambda x: -x[1])}


pf = glob.glob(os.path.join(D, a_name, "s3c_*_profile.json"))
if pf:
    pr = json.load(open(pf[0]))
    tr = kinds(pr["train"]["top"])
    fills = sum(ms for n, c, ms in pr["train"]["top"] if "FillFunctor<int>" in n) / 1e3
    out["profile_train"] = dict(kernel_s=round(sum(tr.values()), 3), by_kind=tr, tokens=pr["train"]["tokens"],
                                wall_s_unprofiled=pr["row"]["train_s"], int_fill_s=round(fills, 3),
                                top=[[n[:90], c, ms] for n, c, ms in pr["train"]["top"] if not NOT.search(n)][:12])
    out["profile_optimizer"] = kinds(pr["optimizer"]["top"])

# cost of the 9 runs: setup from job events (A), 200 steps, exams as W3t
if "A" in out:
    ev = open(os.path.join(D, "job_events.txt")).read()
    t0 = int(re.search(rf"\+(\d+)s {a_name} start", ev).group(1))
    t1 = int(re.search(rf"\+(\d+)s {a_name} exit", ev).group(1))
    setup = (t1 - t0) - A["summ"]["wall_s"]
    exam = W3T["projection"]["exam_s_assumed"]
    st = out["A"]["step_s"]
    proj = {"now (A)": st}
    if "B" in out and out["B"]["ratio"] > 1:
        proj["with drafting"] = st - out["A"]["gen_s"] + out["A"]["gen_s"] / out["B"]["ratio"]
    if out["ns"]:
        ns_save = out["ns"]["fp32"]["s"] - out["ns"]["bf16"]["s"]
        for k in list(proj):
            proj[k + " + bf16 Newton-Schulz"] = proj[k] - ns_save
    out["projection"] = {k: dict(step_s=round(v, 1), hours_per_run=round((200 * v + setup + exam) / 3600, 2),
                                 units_9_runs=round(9 * (200 * v + setup + exam) / 3600 * rate))
                         for k, v in proj.items()}
    out["projection_setup_s"] = round(setup)
    out["w3t_units_9_runs"] = W3T["projection"]["units_9_runs"]
json.dump(out, open(os.path.join(D, "w3u_summary.json"), "w"), indent=1)
print(json.dumps({k: out.get(k) for k in ("lines", "A", "B", "memory", "ns", "projection", "profile_train")},
                 indent=1, default=str)[:9000])
