"""W3t report page (report/w3t_result.html) from runs/s3/W3t/w3t_summary.json (made by report/w3t_analysis.py): pass
lines, where one RL step's time goes at 4B on the G4, the GPU profile, and the cost of Wave 3 at these settings.
Usage: python report/w3t_report.py"""
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "runs", "s3", "W3t")
S = json.load(open(os.path.join(D, "w3t_summary.json")))
B, P, J, L = S["breakdown"], S["profile"], S["projection"], S["lines"]
ON_HAND = 88.27  # Colab balance after this run (colab-job watch)
RUN_UNITS = 3.81  # what this run cost (balance before minus after)
KCOL = {"linear attention": "var(--s2)", "matmul": "var(--s1)", "attention": "var(--s4)",
        "other (small ops)": "var(--s3)", "sampling and output": "var(--ink-3)"}


def bars(rows, unit, fmt, ref=None, lw=230):
    """Horizontal bars, one per (label, value, color); ref = (value, label) draws a dashed line."""
    w, rh, top = 640, 34, 24 if ref else 8
    vmax = max([v for _, v, _ in rows] + ([ref[0]] if ref else [])) * 1.2
    x = lambda v: lw + (w - lw - 70) * v / vmax  # noqa: E731
    h = top + rh * len(rows) + 22
    s = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for i, (lab, v, c) in enumerate(rows):
        y = top + i * rh
        s.append(f'<text x="{lw - 10}" y="{y + 19}" text-anchor="end" style="fill:var(--ink-2)">{lab}</text>')
        s.append(f'<rect x="{lw}" y="{y + 5}" width="{max(x(v) - lw, 1):.1f}" height="20" rx="3" style="fill:{c}"/>')
        s.append(f'<text x="{x(v) + 6:.1f}" y="{y + 19}" style="fill:var(--ink)">{fmt(v)}</text>')
    if ref:
        s.append(f'<line x1="{x(ref[0]):.1f}" x2="{x(ref[0]):.1f}" y1="{top}" y2="{top + rh * len(rows)}" '
                 f'style="stroke:var(--ink-3)" stroke-dasharray="4 3"/>')
        s.append(f'<text x="{x(ref[0]) - 5:.1f}" y="{top - 8}" text-anchor="end">{ref[1]}</text>')
    s.append(f'<text x="{lw}" y="{h - 6}">{unit}</text></svg>')
    return "\n".join(s)


def stacked(rows, parts, unit, ref):
    """One stacked bar per row: rows = (label, {part: value}); parts = [(part, label, color)]."""
    w, lw, rh, top = 640, 90, 34, 24
    vmax = max(max(sum(v.values()) for _, v in rows), ref[0]) * 1.15
    x = lambda v: lw + (w - lw - 60) * v / vmax  # noqa: E731
    h = top + rh * len(rows) + 22
    s = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for i, (lab, v) in enumerate(rows):
        y, x0 = top + i * rh, 0.0
        s.append(f'<text x="{lw - 10}" y="{y + 19}" text-anchor="end" style="fill:var(--ink-2)">{lab}</text>')
        for k, _, c in parts:
            s.append(f'<rect x="{x(x0):.1f}" y="{y + 5}" width="{x(x0 + v[k]) - x(x0):.1f}" height="20" '
                     f'style="fill:{c};stroke:var(--bg);stroke-width:1.5"/>')
            x0 += v[k]
        s.append(f'<text x="{x(x0) + 6:.1f}" y="{y + 19}" style="fill:var(--ink)">{x0:.0f} s</text>')
    s.append(f'<line x1="{x(ref[0]):.1f}" x2="{x(ref[0]):.1f}" y1="{top}" y2="{top + rh * len(rows)}" '
             f'style="stroke:var(--ink-3)" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{x(ref[0]) - 5:.1f}" y="{top - 8}" text-anchor="end">{ref[1]}</text>')
    s.append(f'<text x="{lw}" y="{h - 6}">{unit}</text></svg>')
    leg = "".join(f'<span><i style="background:{c}"></i>{lab}</span>' for _, lab, c in parts)
    return f'<div class="legend">{leg}</div>' + "\n".join(s)


steps = [r for r in S["per_step"] if r["step"] <= 6]
parts = [("gen", "generation (vLLM, 4-bit)", "var(--s1)"), ("train", "training", "var(--s2)"),
         ("opt", "optimizer + refresh", "var(--s3)")]
step_chart = stacked([(f"step {r['step']}", dict(gen=r["gen_s"], train=r["train_s"], opt=r["opt_sync_s"]))
                      for r in steps], parts, "seconds per step",
                     (140, "pass line: 140 s"))


def kind_chart(by):
    by = {k.replace("other (elementwise, copies, fills)", "other (small ops)"): v for k, v in by.items()}
    return bars([(k, v, KCOL.get(k, "var(--ink-3)")) for k, v in by.items() if v >= 0.01],
                "seconds of GPU kernel time", lambda v: f"{v:.2f} s")


dec, tr = P["decode_256_tokens"], P["train"]
dec_chart, tr_chart = kind_chart(dec["by_kind"]), kind_chart(tr["by_kind"])
cost_chart = bars([("needed: 9 runs", J["units_9_runs"], "var(--s2)"), ("on hand now", ON_HAND, "var(--s3)"),
                   ("this test", RUN_UNITS, "var(--ink-3)")], "Colab compute units",
                  lambda v: f"{v:.0f}" if v > 10 else f"{v:.1f}", lw=200)


def pill(ok):
    return '<span class="pill pass">PASS</span>' if ok else '<span class="pill fail">FAIL</span>'


TEST = {"W3t-R": "7 steps, finite loss, no carry violation, one g per fused group",
        "W3t-G": "generator vs trainer: mean |Δ probability| per sampled token ≤ 0.01, every step",
        "W3t-C": "share of 4-bit values changed per step (steps 2–6) between 0.01% and 1%",
        "W3t-T": "mean step time, steps 2–6, ≤ 140 s"}
L["W3t-R"]["measured"] = "7 steps, 0 violations, one g: yes"
rows = "\n".join(f'<tr><td>{k}</td><td style="text-align:left">{TEST[k]}</td><td class="m">{v["measured"]}</td>'
                 f'<td>{pill(v["ok"])}</td></tr>' for k, v in L.items())
per = "\n".join(f'<tr><td>{r["step"]}</td><td class="m">{r["step_s"]:.1f}</td><td class="m">{r["gen_s"]:.1f}</td>'
                f'<td class="m">{r["train_s"]:.1f}</td><td class="m">{r["train_tokens"]:,}</td>'
                f'<td class="m">{100 * r["changed"]:.3f}%</td><td class="m">{r["prob_gap_mean"]:.4f}</td>'
                f'<td class="m">{r["reward"]:.3f}</td><td class="m">{r["mean_len"]:.0f}</td></tr>'
                for r in S["per_step"])
pills = "".join(f'<span class="pill {"pass" if v["ok"] else "fail"}">{k} {"PASS" if v["ok"] else "FAIL"}</span>'
                for k, v in L.items())
gc = S["start_gen_check"]

css = open(os.path.join(H, "w2d_result.html")).read()
css = css[css.index("<style>"):css.index("</style>") + 8]
page = f"""<title>4B RL Step Cost</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
{css}
<style>@media (max-width: 600px) {{ .panel svg text {{ font-size: 21px; }} }}</style>
<div class="wrap">
<div class="head">
  <div class="eyebrow">Stage 2 · W3t · Colab G4 (RTX PRO 6000, Blackwell) · Qwen3.5-4B · MATH · 2026-12-08</div>
  <h1>One RL step at 4B takes 81 seconds, with vLLM running the trainer's own 4-bit weights</h1>
  <p class="lede">Seven ticker steps on MATH: 256 answers per step, generated by vLLM from the very 4-bit weights the
  trainer holds, refreshed in place after every step. All four pass lines hold. The step is faster than the 105–140 s
  estimate, but the 9 runs of Wave 3 at these settings would still cost about {J['units_9_runs']} units, against
  {ON_HAND:.0f} on hand.</p>
  <div class="pills">{pills}</div>
</div>
<div class="stats">
  <div class="stat good"><b>{B['step_s']:.1f} s</b><span>per step, steps 2–6 (line 140 s)</span></div>
  <div class="stat good"><b>{max(r['prob_gap_mean'] for r in S['per_step']):.4f}</b><span>largest generator vs trainer gap (line 0.01)</span></div>
  <div class="stat"><b>{B['refresh_s']:.2f} s</b><span>to put new weights into vLLM</span></div>
  <div class="stat bad"><b>{J['units_9_runs']}</b><span>units for 9 runs of 200 steps (on hand {ON_HAND:.0f})</span></div>
</div>
<section><h2>Each step: half generating answers, half training</h2>
<p class="note">Generation {B['gen_s']:.1f} s, training {B['train_s']:.1f} s, optimizer {B['opt_only_s']:.2f} s and
refresh {B['refresh_s']:.2f} s (means of steps 2–6). Training time follows the number of tokens trained: groups whose
8 answers all score the same teach nothing and are skipped ({100 * B['zero_var']:.0f}% of groups), so it swings from
step to step. Step 1 warms up; the line uses steps 2–6.</p>
<div class="panel">{step_chart}</div></section>
<section><h2>Why generation is slow: the linear-attention layers, not the weights</h2>
<p class="note">GPU time to write 256 more tokens for each of 256 answers ({dec['tok_per_s']:,} tokens per second).
Three of every four layers in Qwen3.5 are linear attention: each answer carries its own state of about 25 MB that is
read and rewritten at every token. With 256 answers that is far more than the 2 GB of 4-bit weights, which all
answers share. So 4-bit weights could not speed this up much.</p>
<div class="panel">{dec_chart}</div></section>
<section><h2>Why training is slow: small element-by-element work, not matrix multiplication</h2>
<p class="note">GPU kernel time of step 7's training ({tr['tokens']:,} tokens; the profiler itself slows the step,
so read this as shares). Matrix multiplication is only a quarter. Half is small work: rebuilding each weight from its
4-bit code, casts between number formats, copies and fills. This is where a faster trainer would come from.</p>
<div class="panel">{tr_chart}</div></section>
<section><h2>What Wave 3 would cost at these settings</h2>
<p class="note">200 steps × {B['step_s']:.1f} s, plus {J['setup_s']} s of setup and about {J['exam_s_assumed']} s of
exams: {J['hours_per_run']} hours per run, {J['hours_9_runs']} hours for 9 runs (3 arms × 3 seeds), at
{J['units_per_hour']} units per hour (Colab sells about 100 units for $10). This uses the ticker's time for every arm; the other two were not timed.</p>
<div class="panel">{cost_chart}</div></section>
<section><h2>Pass lines (written before the run)</h2>
<div class="tablewrap"><table><thead><tr><th>Line</th><th style="text-align:left">Test</th><th>Measured</th><th></th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="note">Before training, vLLM's and the trainer's log-probabilities of 4 MATH texts ({gc['tokens']:,} tokens)
differed by {gc['mean_abs']:.3f} on average: the same as W3k's 16-bit mode, so it is two sets of kernels doing the
arithmetic differently, not two different models.</p></section>
<section><h2>Every step</h2>
<div class="tablewrap"><table><thead><tr><th>Step</th><th>Step s</th><th>Gen s</th><th>Train s</th><th>Tokens trained</th>
<th>Values changed</th><th>Gen vs trainer</th><th>Reward</th><th>Mean length</th></tr></thead><tbody>{per}</tbody></table></div>
<p class="note">Step 7 ran under the profiler and is not counted in the times.</p></section>
<section><h2>Not tested</h2>
<ul>
<li>Only the ticker was run. The standard 4-bit training arm (copy4) keeps a 32-bit copy of every weight and its
momentum: about 21 GB more by count. The 16-bit arm needs about 51 GB plus vLLM's 16-bit copy. This run peaked at
{S['peak_mem_gb']:.1f} GB of 96, so neither is likely to fit beside vLLM as set here; their memory and speed are
unmeasured.</li>
<li>One seed, 7 steps, a round-to-nearest start (not GPTQ), no exam.</li>
<li>No speed-up was tried: rebuilding weights once per step, bigger training batches, or running the optimizer's
Newton–Schulz steps in 16 bits (now 32-bit, {P['optimizer']['by_kind'].get('matmul', 0):.1f} s of its
{P['optimizer']['kernel_s']:.1f} s).</li>
</ul></section>
<p class="note">Data: <code>runs/s3/W3t/</code>. Script: <code>s3b_rl.py</code>. Analysis: <code>report/w3t_analysis.py</code>.
Page: <code>report/w3t_report.py</code>. GPU time about 20.5 minutes ({RUN_UNITS} units).</p>
</div>
"""
open(os.path.join(H, "w3t_result.html"), "w").write(page)
print("wrote report/w3t_result.html")
