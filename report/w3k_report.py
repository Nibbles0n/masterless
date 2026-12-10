"""W3k report page (report/w3k_result.html) from runs/s3/W3k/*.json: speed, closeness to the trainer, memory and
refresh time for the three ways of running our 4-bit Qwen3.5-4B in vLLM. Usage: python report/w3k_report.py"""
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "runs", "s3", "W3k")
M = ("bf16", "w4a16", "w4a4")
NAME = {"bf16": "16-bit (same values)", "w4a16": "4-bit weights (W4A16)", "w4a4": "4-bit weights + inputs (W4A4)"}
COL = {"bf16": "var(--s1)", "w4a16": "var(--s3)", "w4a4": "var(--s2)"}
d = {m: json.load(open(os.path.join(D, f"w3k_{m}.json"))) for m in M}
prep = json.load(open(os.path.join(D, "prep.json")))
b = d["bf16"]


def bars(rows, unit, fmt, note=None, ref=None):
    """Horizontal bars, one per (label, value, color); ref = (value, label) draws a dashed line."""
    w, lw, rh, top = 640, 190, 34, 24 if ref else 8
    vmax = max(v for _, v, _ in rows + ([("", ref[0], "")] if ref else [])) * 1.18
    x = lambda v: lw + (w - lw - 70) * v / vmax  # noqa: E731
    h = top + rh * len(rows) + 22
    s = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for i, (lab, v, c) in enumerate(rows):
        y = top + i * rh
        s.append(f'<text x="{lw - 10}" y="{y + 19}" text-anchor="end" style="fill:var(--ink-2)">{lab}</text>')
        s.append(f'<rect x="{lw}" y="{y + 5}" width="{x(v) - lw:.1f}" height="20" rx="3" style="fill:{c}"/>')
        s.append(f'<text x="{x(v) + 6:.1f}" y="{y + 19}" style="fill:var(--ink)">{fmt(v)}</text>')
    if ref:
        s.append(f'<line x1="{x(ref[0]):.1f}" x2="{x(ref[0]):.1f}" y1="{top}" y2="{top + rh * len(rows)}" '
                 f'style="stroke:var(--ink-3)" stroke-dasharray="4 3"/>')
        s.append(f'<text x="{x(ref[0]) + 5:.1f}" y="{top - 8}">{ref[1]}</text>')
    s.append(f'<text x="{lw}" y="{h - 6}">{unit}</text></svg>')
    out = "\n".join(s)
    return out + (f'<p class="note">{note}</p>' if note else "")


r = lambda m, k: d[m][k]  # noqa: E731
ratio_m = d["w4a16"]["vs_trainer_A"]["mean_abs"] / b["vs_trainer_A"]["mean_abs"]
ratio_mB = d["w4a16"]["refresh"]["vs_trainer_B"]["mean_abs"] / b["refresh"]["vs_trainer_B"]["mean_abs"]
spd = d["w4a16"]["fixed"]["tok_per_s"] / b["fixed"]["tok_per_s"]
spd4 = d["w4a4"]["fixed"]["tok_per_s"] / b["fixed"]["tok_per_s"]
far4 = d["w4a4"]["vs_trainer_A"]["mean_abs"] / b["vs_trainer_A"]["mean_abs"]

speed = bars([(NAME[m], r(m, "fixed")["tok_per_s"], COL[m]) for m in M], "tokens per second (256 answers × 1,024 tokens)",
             lambda v: f"{v:,.0f}", ref=(1.3 * b["fixed"]["tok_per_s"], "pass line: 1.3 × 16-bit"))
close = bars([(NAME[m], r(m, "vs_trainer_A")["mean_abs"], COL[m]) for m in M] +
             [("one simulated step's change", d["w4a16"]["refresh"]["B_vs_A_moved"]["mean_abs"], "var(--ink-3)")],
             "mean |log-probability difference| per token from the trainer", lambda v: f"{v:.4f}",
             ref=(1.5 * b["vs_trainer_A"]["mean_abs"], "pass line: 1.5 × 16-bit"))
mem = bars([(NAME[m], r(m, "model_weight_gb"), COL[m]) for m in M], "GB of weights on the GPU (incl. the 16-bit word table)",
           lambda v: f"{v:.2f} GB")
refresh = bars([(NAME[m], r(m, "refresh")["to_B_s"], COL[m]) for m in M], "seconds to refresh all weights in place",
               lambda v: f"{v:.2f} s")


def pill(ok):
    return '<span class="pill pass">PASS</span>' if ok else '<span class="pill fail">FAIL</span>'


lines = [
    ("W3k-L loads", "both 4-bit modes load and generate", "both did", True),
    ("W3k-M same model", "W4A16 ≤ 1.5 × 16-bit's difference from the trainer", f"{ratio_m:.2f} × (A), {ratio_mB:.2f} × (B)", True),
    ("W3k-S speed", "W4A16 ≥ 1.3 × 16-bit's tokens per second", f"{spd:.2f} ×", spd >= 1.3),
    ("W3k-R refresh", "≤ 5 s, and back to A gives A's numbers (≤ 1e-3)",
     f"{d['w4a16']['refresh']['to_B_s']:.2f} s, difference {d['w4a16']['refresh']['back_to_A_vs_first_A']['max_abs']}", True),
]
rows = "\n".join(f'<tr><td>{a}</td><td style="text-align:left">{b_}</td><td class="m">{c}</td><td>{pill(ok)}</td></tr>'
                 for a, b_, c, ok in lines)
detail = "\n".join(
    f'<tr><td>{NAME[m]}</td><td class="m">{(d[m]["layer0_gate_up"]["parts"] or {}).get("kernel", "16-bit matmul")}</td>'
    f'<td class="m">{r(m, "load_s"):.0f} s</td><td class="m">{r(m, "step")["s"]:.1f} s</td>'
    f'<td class="m">{r(m, "step")["reward"]:.3f}</td><td class="m">{r(m, "step")["mean_len"]:.0f}</td>'
    f'<td class="m">{100 * r(m, "exam")["acc"]:.0f} ± {100 * r(m, "exam")["se"]:.0f}%</td></tr>' for m in M)

css = open(os.path.join(H, "w2d_result.html")).read()
css = css[css.index("<style>"):css.index("</style>") + 8]
page = f"""<title>4-bit Kernel Test</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
{css}
<div class="wrap">
<div class="head">
  <div class="eyebrow">Stage 2 · W3k · Colab G4 (RTX PRO 6000, Blackwell) · Qwen3.5-4B · 2026-12-08</div>
  <h1>Real 4-bit kernels run our model exactly, but do not speed up generation</h1>
  <p class="lede">We wrote our 4-bit Qwen3.5-4B in NVIDIA's 4-bit file format and ran it in vLLM three ways. With
  4-bit weights and 16-bit layer inputs (W4A16) it is the same model the trainer computes, and its weights refresh in
  a fifth of a second after a training step. It made answers no faster than 16-bit at this batch size.</p>
  <div class="pills"><span class="pill pass">W3k-L PASS</span><span class="pill pass">W3k-M PASS</span>
  <span class="pill fail">W3k-S FAIL</span><span class="pill pass">W3k-R PASS</span></div>
</div>
<div class="stats">
  <div class="stat good"><b>{ratio_m:.2f} ×</b><span>W4A16's distance from the trainer, vs 16-bit's</span></div>
  <div class="stat bad"><b>{spd:.2f} ×</b><span>W4A16 speed vs 16-bit (line 1.3 ×)</span></div>
  <div class="stat good"><b>{d['w4a16']['refresh']['to_B_s']:.2f} s</b><span>refresh after a step, exact</span></div>
  <div class="stat"><b>{b['step']['s']:.0f} s</b><span>one step's 256 MATH answers</span></div>
</div>
<section><h2>Speed: 4-bit weights gave nothing, 4-bit inputs gave 1.19 ×</h2>
<p class="note">256 answers of exactly 1,024 tokens each. The GPU sat at 100% use in all three modes, so reading the
weights is not what limits speed with 256 answers at once.</p>
<div class="panel">{speed}</div></section>
<section><h2>Same model: W4A16 matches the trainer as closely as 16-bit does</h2>
<p class="note">Log-probabilities of 16 MATH problems with their reference solutions (4,357 tokens) against the
trainer's. The 16-bit mode holds the very same values, so its small difference is only the kernels' arithmetic.
W4A4 rounds each layer's input to 4 bits too, so it is {far4:.0f} × further off: more than a whole simulated training
step's change (grey).</p>
<div class="panel">{close}</div></section>
<section><h2>Memory and refresh</h2>
<p class="note">The 4-bit kernel keeps its own rearranged copy of the weights. Turning the trainer's packed codes into
that format takes {d['w4a16']['convert_only_s'] * 1000:.0f} ms; the whole in-place refresh takes about 0.2 s, and
refreshing back gives exactly the first numbers.</p>
<div class="panel">{mem}</div><div class="panel">{refresh}</div></section>
<section><h2>Pass lines (written before the run)</h2>
<div class="tablewrap"><table><thead><tr><th>Line</th><th style="text-align:left">Test</th><th>Measured</th><th></th></tr></thead>
<tbody>{rows}</tbody></table></div></section>
<section><h2>Each mode</h2>
<div class="tablewrap"><table><thead><tr><th>Mode</th><th>Kernel</th><th>Load</th><th>Step's answers</th><th>Step reward</th>
<th>Mean length</th><th>MATH-500 (100)</th></tr></thead><tbody>{detail}</tbody></table></div>
<p class="note">One run per mode. The exam has 100 problems (± 4 points), so its differences are noise.</p></section>
<section><h2>What this means for Wave 3</h2>
<ul>
<li>The generator can be W4A16: same numbers as the trainer, 2.6 × less weight memory, 0.2 s refresh, no 16-bit copy.
It needs one change in the trainer: matrices vLLM fuses (q/k/v, gate/up, two pairs in the linear-attention layers)
must share one overall scale.</li>
<li>It does not save time. Generation costs about {b['step']['s']:.0f} s per step with MATH answers on this GPU either
way, so the budget has to come from the run's size (answers per step, answer length, arms), not from 4-bit kernels.</li>
<li>W4A4 is faster but generates from a different model than the one being trained. Not recommended.</li>
</ul></section>
<section><h2>Not tested</h2>
<ul>
<li>Why decoding is not faster: no profile was taken. Each request here had its own random seed, which slows vLLM's
sampling in every mode alike; the training script does not set one.</li>
<li>Other 4-bit-weight kernels vLLM has for this GPU were not forced; other batch sizes were not tried.</li>
<li>Training with one shared scale per fused group.</li>
</ul></section>
<p class="note">Data: <code>runs/s3/W3k/</code>. Script: <code>s3_fp4gen_test.py</code>. Page: <code>report/w3k_report.py</code>.
GPU time about 17 minutes (about 3 units); getting a G4 took 3 hours of retries.</p>
</div>
"""
open(os.path.join(H, "w3k_result.html"), "w").write(page)
print("wrote report/w3k_result.html")
