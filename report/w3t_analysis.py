"""W3t analysis (STAGE2_PLAN.md, W3t): pass lines, the time breakdown of one RL step at 4B on the G4, and what the 9
Wave 3 runs would cost at these settings. Reads runs/s3/W3t/s3b_*.json, *_profile.json, job_events.txt; writes
runs/s3/W3t/w3t_summary.json. Usage: python report/w3t_analysis.py [UNITS_PER_HOUR]"""
import glob
import json
import math
import os
import re
import sys

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "runs", "s3", "W3t")
rate = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0  # Colab units per G4 hour (measured from the balance)
summ = json.load(open(next(f for f in glob.glob(os.path.join(D, "s3b_*.json")) if not f.endswith("_profile.json"))))
prof_f = glob.glob(os.path.join(D, "s3b_*_profile.json"))
prof = json.load(open(prof_f[0])) if prof_f else None
rows = summ["train"]
timed = [r for r in rows if r["step"] in range(2, 7)]  # the lines use steps 2-6 (1 warms up, 7 is profiled)
mean = lambda k, rs=timed: sum(r[k] for r in rs) / len(rs)  # noqa: E731

# pass lines
gaps = [r.get("prob_gap_mean") for r in rows]
lines = {
    "W3t-R": dict(ok=len(rows) == 7 and all(math.isfinite(r["loss"]) for r in rows)
                  and summ.get("carry_violations") == 0 and summ.get("fused_g_equal") is True,
                  measured=f"{len(rows)} steps, carry violations {summ.get('carry_violations')}, "
                           f"one g per fused group: {summ.get('fused_g_equal')}"),
    "W3t-G": dict(ok=all(g is not None and g <= 0.01 for g in gaps), measured=f"largest {max(g or 0 for g in gaps):.5f}"),
    "W3t-C": dict(ok=1e-4 <= mean("changed") <= 1e-2, measured=f"{100 * mean('changed'):.4f}%"),
    "W3t-T": dict(ok=mean("step_s") <= 140, measured=f"{mean('step_s'):.1f} s"),
}

# breakdown and a rough training speed: forward + recomputed forward + backward = 8 multiply-adds per weight per token
n_w = summ["decoder_matrix_weights"] + 2560 * 248320  # decoder matrices + the output layer (tied embedding)
br = dict(step_s=mean("step_s"), gen_s=mean("gen_s"), train_s=mean("train_s"), opt_sync_s=mean("opt_sync_s"),
          refresh_s=mean("refresh_s") if timed[0].get("refresh_s") is not None else None,
          train_tokens=mean("train_tokens"), trained_seqs=mean("trained_seqs"), mean_len=mean("mean_len"),
          truncated=mean("truncated"), reward=mean("reward"), zero_var=mean("zero_var"))
br["opt_only_s"] = br["opt_sync_s"] - (br["refresh_s"] or 0)
br["train_tflops"] = 8 * n_w * br["train_tokens"] / br["train_s"] / 1e12
br["gen_tok_per_s"] = 256 * br["mean_len"] / br["gen_s"]

# run time: setup = the run's wall time from job_events minus the training loop's wall time
ev = open(os.path.join(D, "job_events.txt")).read()
t_start = int(re.search(r"\+(\d+)s run start", ev).group(1))
t_end = int(re.search(r"\+(\d+)s run exit", ev).group(1))
setup_s = (t_end - t_start) - summ["wall_s"]
exam_s = 2 * 5 * 20  # two MATH-500 exams per run, 500 problems; W3k: 100 problems in about 20 s
per_run_h = (200 * br["step_s"] + setup_s + exam_s) / 3600
proj = dict(units_per_hour=rate, setup_s=round(setup_s), exam_s_assumed=exam_s, hours_per_run=round(per_run_h, 2),
            hours_9_runs=round(9 * per_run_h, 1), units_9_runs=round(9 * per_run_h * rate),
            note="ticker timing used for all three arms; copy4 and 16-bit not timed")

out = dict(lines={k: v for k, v in lines.items()}, breakdown={k: (round(v, 4) if isinstance(v, float) else v)
                                                              for k, v in br.items()},
           projection=proj, start_gen_check=summ.get("start_gen_check"), refresh_mode=summ.get("refresh_mode"),
           full_reload_error=summ.get("full_reload_error"), kernel=summ.get("kernel"),
           peak_mem_gb=summ.get("peak_mem_gb"), setup_peak_mem_gb=summ.get("setup_peak_mem_gb"),
           gpu=summ.get("gpu"), per_step=[{k: r.get(k) for k in ("step", "step_s", "gen_s", "train_s", "opt_sync_s",
                                                                  "refresh_s", "train_tokens", "changed", "prob_gap_mean",
                                                                  "reward", "mean_len", "truncated", "mem_gb")}
                                          for r in rows])
# Profile. s3b_rl.py's own sorting (by_kind in the profile file) is wrong: it counts profiler bookkeeping rows
# ("Command Buffer Full", which also matched "mma") and operator rows (aten::mm ...) whose kernels are listed again.
# Here only GPU kernel rows are kept, from the saved list of the 300 largest rows per phase.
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
        k = next((k for k, rx in KINDS if re.search(rx, n)), "other (elementwise, copies, fills)")
        o[k] = o.get(k, 0.0) + ms / 1e3
    return o


if prof:
    P = {}
    for ph in ("train", "optimizer", "refresh"):
        c = kinds(prof[ph]["top"])
        P[ph] = dict(wall_s_profiled=prof[ph]["wall_s"], kernel_s=round(sum(c.values()), 3),
                     by_kind={k: round(v, 3) for k, v in sorted(c.items(), key=lambda x: -x[1])})
    P["train"].update(step=prof["step"], wall_s_unprofiled_same_step=prof["row"]["train_s"],
                      tokens=prof["train"]["tokens"])
    dd = prof["decode"]
    a, b = kinds(dd["prefill_profile"]["top"]), kinds(dd["prefill_plus_256_profile"]["top"])
    dk = {k: round(b.get(k, 0) - a.get(k, 0), 3) for k in set(a) | set(b)}
    P["decode_256_tokens"] = dict(answers=dd["answers"], context_mean=dd["context_mean"],
                                  wall_s=round(dd["prefill_plus_256_s"] - dd["prefill_s"], 3),
                                  kernel_s=round(sum(dk.values()), 3), tok_per_s=dd["decode_tok_per_s"],
                                  by_kind=dict(sorted(dk.items(), key=lambda x: -x[1])))
    P["prefill"] = dict(wall_s=dd["prefill_s"], kernel_s=round(sum(a.values()), 3),
                        by_kind={k: round(v, 3) for k, v in sorted(a.items(), key=lambda x: -x[1])})
    out["profile"] = P
json.dump(out, open(os.path.join(D, "w3t_summary.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("lines", "breakdown", "projection", "profile")}, indent=1))
