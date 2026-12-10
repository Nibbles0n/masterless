"""Wave 3 visual report: ~/.venvs/masterless/bin/python report/w3_report.py  ->  report/w3_result.html
Reads runs/s3/W3/w3_summary.json (from report/w3_analysis.py). Charts are inline SVG drawn here from the numbers."""
import json, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = json.load(open(os.path.join(ROOT, "runs/s3/W3/w3_summary.json")))
OUT = os.path.join(ROOT, "report/w3_result.html")
A, L, SEEDS = S["arms"], S["lines"], S["seeds"]
ARMS = [("ticker", "Ticker", "s1", "4-bit only, no full-precision copy"),
        ("copy4", "Standard 4-bit (copy4)", "s2", "4-bit with a 32-bit master copy"),
        ("float_gptq", "16-bit, then GPTQ", "s3", "16-bit training, rounded to 4 bits at the end")]


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


# ---- chart 1: exam curve (mean over seeds) ----
def curve(arm):
    steps = [st for st, _ in S["curves"][f"{arm}_s1"]]
    return [(st, 100 * sum(S["curves"][f"{arm}_s{s}"][i][1] for s in SEEDS) / len(SEEDS)) for i, st in enumerate(steps)]


W1, H1, l1, r1, t1, b1 = 680, 320, 48, 150, 16, 40
x1 = lambda st: l1 + (W1 - l1 - r1) * st / 200
y1 = lambda a: t1 + (H1 - t1 - b1) * (88 - a) / (88 - 66)
g = []
for v in range(66, 89, 4):
    g.append(f'<line x1="{l1}" x2="{W1 - r1}" y1="{y1(v):.1f}" y2="{y1(v):.1f}" class="grid"/>'
             f'<text x="{l1 - 8}" y="{y1(v) + 4:.1f}" class="tick" text-anchor="end">{v}%</text>')
for st in range(0, 201, 50):
    g.append(f'<text x="{x1(st):.1f}" y="{H1 - b1 + 20}" class="tick" text-anchor="middle">{st}</text>')
g.append(f'<text x="{(l1 + W1 - r1) / 2:.0f}" y="{H1 - 4}" class="tick" text-anchor="middle">training step</text>')
ends = []
for arm, name, slot, _ in [("ticker", "Ticker", "s1", 0), ("copy4", "Standard 4-bit", "s2", 0), ("float", "16-bit", "s3", 0)]:
    pts = curve(arm)
    d = " ".join(f"{'M' if i == 0 else 'L'}{x1(st):.1f},{y1(a):.1f}" for i, (st, a) in enumerate(pts))
    g.append(f'<path d="{d}" class="ln" style="stroke:var(--{slot})"/>')
    for st, a in pts:
        g.append(f'<circle cx="{x1(st):.1f}" cy="{y1(a):.1f}" r="4.5" class="dot" style="fill:var(--{slot})" '
                 f'data-tip="{esc(name)}, step {st}: {a:.1f}% (mean of 3 seeds)"/>')
    ends.append([pts[-1][1], name, slot])
gq = A["float_gptq"]["mean"]
g.append(f'<rect x="{x1(200) - 5:.1f}" y="{y1(gq) - 5:.1f}" width="10" height="10" class="dot" '
         f'style="fill:var(--surface);stroke:var(--s3);stroke-width:2" data-tip="16-bit model after GPTQ rounding to 4 bits: {gq:.1f}%"/>')
# direct labels at the right, spread so they don't collide
ends.sort(key=lambda e: -e[0])
ly = []
for a, name, slot in ends:
    y = y1(a) + 4
    if ly and y - ly[-1] < 15:
        y = ly[-1] + 15
    ly.append(y)
    g.append(f'<text x="{x1(200) + 12:.1f}" y="{y:.1f}" class="lab">{esc(name)} {a:.1f}</text>')
chart1 = (f'<svg viewBox="0 0 {W1} {H1}" role="img" aria-label="Exam accuracy over training, mean of three seeds">'
          + "".join(g) + "</svg>")

# ---- chart 2: final 4-bit score per seed ----
W2, rowh, l2, r2 = 680, 58, 190, 24
H2 = rowh * len(ARMS) + 44
x2 = lambda a: l2 + (W2 - l2 - r2) * (a - 78) / (88 - 78)
g = []
for v in range(78, 89, 2):
    g.append(f'<line x1="{x2(v):.1f}" x2="{x2(v):.1f}" y1="8" y2="{H2 - 30}" class="grid"/>'
             f'<text x="{x2(v):.1f}" y="{H2 - 12}" class="tick" text-anchor="middle">{v}%</text>')
for i, (arm, name, slot, sub) in enumerate(ARMS):
    cy = 8 + rowh * i + rowh / 2
    m, se = A[arm]["mean"], A[arm]["se"]
    g.append(f'<text x="0" y="{cy - 2:.1f}" class="lab">{esc(name)}</text>'
             f'<text x="0" y="{cy + 14:.1f}" class="tick">{m:.1f} ± {se:.1f}</text>')
    g.append(f'<line x1="{x2(m - se):.1f}" x2="{x2(m + se):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="err" style="stroke:var(--{slot})"/>'
             f'<line x1="{x2(m):.1f}" x2="{x2(m):.1f}" y1="{cy - 13:.1f}" y2="{cy + 13:.1f}" class="mean" style="stroke:var(--{slot})" '
             f'data-tip="{esc(name)}: mean {m:.2f}%, standard error {se:.2f}"/>')
    for j, (s, a) in enumerate(zip(SEEDS, A[arm]["per_seed"])):
        off = [-7, 0, 7][j] if sum(1 for b in A[arm]["per_seed"] if b == a) > 1 else 0
        g.append(f'<circle cx="{x2(a):.1f}" cy="{cy + off:.1f}" r="5" class="dot" style="fill:var(--{slot})" '
                 f'data-tip="{esc(name)}, seed {s}: {a:.1f}%"/>')
chart2 = (f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Final 4-bit exam score per seed">' + "".join(g) + "</svg>")

# ---- chart 3: pass lines ----
LN = [("W3-A", "Ticker − 16-bit + GPTQ"), ("W3-B", "Ticker − standard 4-bit"), ("W3-C", "Ticker − 16-bit, unrounded")]
W3, rowh3, l3, r3 = 680, 62, 230, 24
H3 = rowh3 * 3 + 44
x3 = lambda d: l3 + (W3 - l3 - r3) * (d + 8) / 10
g = []
for v in range(-8, 3, 2):
    g.append(f'<line x1="{x3(v):.1f}" x2="{x3(v):.1f}" y1="8" y2="{H3 - 30}" class="{"zero" if v == 0 else "grid"}"/>'
             f'<text x="{x3(v):.1f}" y="{H3 - 12}" class="tick" text-anchor="middle">{v:+d}</text>'.replace('+0<', '0<'))
for i, (k, name) in enumerate(LN):
    r = L[k]; cy = 8 + rowh3 * i + rowh3 / 2
    lo, hi, m, T = r["mean"] - 2 * r["se"], r["mean"] + 2 * r["se"], r["mean"], r["threshold"]
    g.append(f'<text x="0" y="{cy - 2:.1f}" class="lab">{k}: {esc(name)}</text>'
             f'<text x="0" y="{cy + 14:.1f}" class="tick">line: low end above {T}</text>')
    g.append(f'<rect x="{x3(-8):.1f}" y="{cy - 16:.1f}" width="{x3(T) - x3(-8):.1f}" height="32" class="failzone"/>')
    g.append(f'<line x1="{x3(T):.1f}" x2="{x3(T):.1f}" y1="{cy - 18:.1f}" y2="{cy + 18:.1f}" class="thr"/>')
    g.append(f'<line x1="{x3(lo):.1f}" x2="{x3(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="err" style="stroke:var(--fg)"/>')
    g.append(f'<circle cx="{x3(m):.1f}" cy="{cy:.1f}" r="5.5" class="dot" style="fill:var(--fg)" '
             f'data-tip="{k}: mean {m:+.2f} points, standard error {r["se"]:.2f}; low end {r["mean_minus_2se"]:+.2f}, needed above {T}: FAIL"/>')
    for s, d in zip(SEEDS, r["diffs"]):
        g.append(f'<circle cx="{x3(d):.1f}" cy="{cy - 10:.1f}" r="3" class="seed" data-tip="{k}, seed {s}: {d:+.1f} points"/>')
chart3 = (f'<svg viewBox="0 0 {W3} {H3}" role="img" aria-label="Pass lines: differences with their ranges">' + "".join(g) + "</svg>")

# ---- tables ----
rows = "".join(f"<tr><td>{esc(n)}</td>" + "".join(f"<td>{a:.1f}</td>" for a in A[k]["per_seed"])
               + f"<td><b>{A[k]['mean']:.2f} ± {A[k]['se']:.2f}</b></td></tr>"
               for k, n in [("ticker", "Ticker"), ("copy4", "Standard 4-bit (copy4)"), ("float_gptq", "16-bit, then GPTQ"),
                            ("float", "16-bit, not rounded"), ("float_rtn", "16-bit, rounded to nearest")])
lrows = "".join(f"<tr><td>{k}</td><td>{esc(n)}</td><td>{', '.join(f'{d:+.1f}' for d in L[k]['diffs'])}</td>"
                f"<td>{L[k]['mean']:+.2f} ± {L[k]['se']:.2f}</td><td>{L[k]['mean_minus_2se']:+.2f}</td><td>above {L[k]['threshold']}</td>"
                f"<td><span class='pill fail'>fail</span></td></tr>" for k, n in LN)
names = {"ticker": "Ticker", "copy4": "Standard 4-bit", "float": "16-bit + GPTQ"}
mrows = ""
for s in SEEDS:
    for a in ["ticker", "copy4", "float"]:
        m = S["money"][f"{a}_s{s}"]
        mrows += f"<tr><td>{names[a]}, seed {s}</td><td>{len(m['attempts'])}</td><td>${m['total']:.2f}</td></tr>"
pv = S["problem_view"]["ticker_vs_float_gptq"]
gain = {a: A[a]["mean"] - (S["start_4bit"]["mean"] if a != "float" else S["start_16bit"]["mean"]) for a in ["ticker", "copy4", "float"]}
ch_t = 100 * sum(S["runs"][f"ticker_s{s}"]["changed_mean"] for s in SEEDS) / 3
ch_c = 100 * sum(S["runs"][f"copy4_s{s}"]["changed_mean"] for s in SEEDS) / 3

html = f"""<title>Wave 3 Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap">
<style>
/* one reading column; charts full column width; tables scroll on their own */
:root {{ --bg:#f7f8fa; --surface:#ffffff; --fg:#1a1d23; --muted:#5d6470; --line:#dde1e7; --grid:#e8ebf0;
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --bad:#c62f30; --badbg:#fbe9e9; --ok:#0f7a2a;
  --display:"Space Grotesk",system-ui,sans-serif; --body:Inter,system-ui,sans-serif; --mono:"JetBrains Mono",ui-monospace,monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#14161a; --surface:#1c1f24; --fg:#eceef2; --muted:#9aa1ad;
  --line:#2e333b; --grid:#262a31; --s1:#338ced; --s2:#e76624; --s3:#00a888; --bad:#f07272; --badbg:#3a1f22; --ok:#4cc46a; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#14161a; --surface:#1c1f24; --fg:#eceef2; --muted:#9aa1ad; --line:#2e333b; --grid:#262a31;
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --bad:#f07272; --badbg:#3a1f22; --ok:#4cc46a; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.6 var(--body); }}
main {{ max-width:760px; margin:0 auto; padding-block:32px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px));
  padding-right:max(16px, env(safe-area-inset-right, 0px)); display:flex; flex-direction:column; gap:28px; }}
h1,h2 {{ font-family:var(--display); text-wrap:balance; margin:0; letter-spacing:-0.01em; }}
h1 {{ font-size:2rem; line-height:1.15; }} h2 {{ font-size:1.25rem; }}
p {{ margin:0; max-width:65ch; }} .muted {{ color:var(--muted); }}
.eyebrow {{ font:500 12px/1 var(--mono); text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }}
section {{ display:flex; flex-direction:column; gap:12px; min-width:0; }}
.verdict {{ background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--bad); border-radius:6px; padding:16px 18px;
  display:flex; flex-direction:column; gap:8px; }}
.pill {{ display:inline-block; font:600 11px/1 var(--mono); text-transform:uppercase; letter-spacing:.06em; padding:4px 7px; border-radius:4px; }}
.fail {{ color:var(--bad); background:var(--badbg); }}
.fig {{ background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:14px; overflow-x:auto; }}
.fig svg {{ width:100%; min-width:520px; height:auto; display:block; font-family:var(--body); }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); }}
.legend i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
.grid {{ stroke:var(--grid); stroke-width:1; }} .zero {{ stroke:var(--muted); stroke-width:1; }}
.tick {{ fill:var(--muted); font-size:12px; font-variant-numeric:tabular-nums; }}
.lab {{ fill:var(--fg); font-size:13px; font-weight:500; }}
.ln {{ fill:none; stroke-width:2; }} .dot {{ stroke:var(--surface); stroke-width:2; cursor:default; }}
.err {{ stroke-width:2.5; stroke-linecap:round; }} .mean {{ stroke-width:3; stroke-linecap:round; }}
.seed {{ fill:var(--muted); }} .thr {{ stroke:var(--bad); stroke-width:2; stroke-dasharray:4 3; }}
.failzone {{ fill:var(--badbg); }}
.tbl {{ overflow-x:auto; }} table {{ border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ font-weight:600; color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.05em; }}
ul {{ margin:0; padding-left:20px; display:flex; flex-direction:column; gap:6px; max-width:65ch; }}
#tip {{ position:fixed; pointer-events:none; background:var(--fg); color:var(--bg); font-size:13px; padding:6px 9px; border-radius:5px;
  max-width:280px; z-index:20; }}
</style>
<main>
<header style="display:flex;flex-direction:column;gap:10px">
  <div class="eyebrow">Stage 2 · Wave 3 · Qwen3.5-4B · RL on MATH · 3 methods × 3 seeds</div>
  <h1>The ticker learns, but ends 2–3 points behind</h1>
  <p class="muted">Each method trained the same 4-billion-parameter model for 200 steps of reinforcement learning on
  maths problems, then took the same exam: 500 problems (MATH-500), with the model stored in 4 bits. Finished
  2026-12-10, $45.59 in total.</p>
</header>

<div class="verdict">
  <div><span class="pill fail">all three lines fail</span></div>
  <p>The ticker went from 68.8% to <b>{A['ticker']['mean']:.1f}%</b>. Standard 4-bit training (which keeps a 32-bit
  copy of every weight) reached <b>{A['copy4']['mean']:.1f}%</b>, and 16-bit training rounded to 4 bits with GPTQ
  reached <b>{A['float_gptq']['mean']:.1f}%</b>. The lines, written before the runs, allowed a gap of 2, 3 and 4
  points after an allowance for chance. The gaps were bigger than that.</p>
</div>

<section>
  <h2>Exam score during training</h2>
  <p class="muted">Mean of 3 seeds. The square at step 200 is the 16-bit model after rounding to 4 bits with GPTQ;
  it lands almost exactly where the 16-bit model was, so the rounding cost nothing. Hover a point for its number.</p>
  <div class="legend"><span><i style="background:var(--s1)"></i>Ticker</span><span><i style="background:var(--s2)"></i>Standard 4-bit</span><span><i style="background:var(--s3)"></i>16-bit (then GPTQ)</span></div>
  <div class="fig">{chart1}</div>
  <p>Gain from each starting point: ticker <b>+{gain['ticker']:.1f}</b> points, standard 4-bit <b>+{gain['copy4']:.1f}</b>
  (same 4-bit start), 16-bit <b>+{gain['float']:.1f}</b> (it starts {S['start_16bit']['mean'] - S['start_4bit']['mean']:.1f}
  points higher because its starting weights are not rounded). The ticker improves as much as 16-bit training does,
  but less than standard 4-bit training from the same start.</p>
</section>

<section>
  <h2>Final 4-bit score, every seed</h2>
  <p class="muted">Dots are the three seeds; the tall tick is the mean and the bar is one standard error each side.</p>
  <div class="fig">{chart2}</div>
  <div class="tbl"><table><thead><tr><th>Method</th><th>Seed 1</th><th>Seed 2</th><th>Seed 3</th><th>Mean ± SE</th></tr></thead><tbody>{rows}</tbody></table></div>
</section>

<section>
  <h2>The pass lines</h2>
  <p class="muted">For each seed, ticker score minus the other method's score. A line passes if the mean minus two
  standard errors (the low end of the bar) is right of the dashed red mark. Small grey dots are single seeds.</p>
  <div class="fig">{chart3}</div>
  <div class="tbl"><table><thead><tr><th>Line</th><th>Comparison</th><th>Per seed</th><th>Mean ± SE</th><th>Low end</th><th>Needed</th><th></th></tr></thead><tbody>{lrows}</tbody></table></div>
  <p>On seeds 1 and 2 alone, W3-C had passed (low end −3.6). Seed 3's ticker scored 80.2, its lowest, and moved it
  under the line. Three seeds is what the plan asked for, so this is the result.</p>
</section>

<section>
  <h2>Other things measured</h2>
  <ul>
    <li><b>Problem by problem</b> (500 problems × 3 seeds): the ticker got {pv['ticker_only_right']} right that the
    GPTQ model missed, and missed {pv['other_only_right']} that it got right.</li>
    <li><b>How much the 4-bit weights move:</b> the ticker changes {ch_t:.3f}% of its 4-bit values per step,
    standard 4-bit training {ch_c:.3f}%, about {ch_t / ch_c:.1f} times fewer. The ticker moves more and still ends lower.</li>
    <li><b>GPTQ vs plain rounding</b> of the 16-bit model: GPTQ {A['float_gptq']['mean']:.1f}%, rounding to nearest
    {A['float_rtn']['mean']:.1f}%. Against plain rounding the ticker is {A['ticker']['mean'] - A['float_rtn']['mean']:+.1f} points.</li>
    <li><b>Memory on the GPU:</b> ticker 79.3 GB, standard 4-bit 72.6 GB (its 32-bit copy was kept in main memory,
    not on the GPU), 16-bit 76.3 GB.</li>
    <li>All 9 runs reached step 200. None stopped for its own reasons.</li>
  </ul>
</section>

<section>
  <h2>Money</h2>
  <p>Total <b>$45.59</b>: $44.93 for the 9 runs, including attempts lost to machines, plus $0.66 for the smoke test.
  My last projection was about $53, so this came in about <b>$7 under</b>. Vast credit left: $27.74. No machine is running.</p>
  <div class="tbl"><table><thead><tr><th>Run</th><th>Attempts</th><th>Cost</th></tr></thead><tbody>{mrows}</tbody></table></div>
</section>

<section>
  <h2>Not tested</h2>
  <ul>
    <li>Only 3 seeds, so the standard error is itself rough.</li>
    <li>One task, one model size, one learning rate, 200 steps. Whether the gap shrinks or grows with longer training is unknown.</li>
    <li>The analysis script was written after the runs ended; the lines and the rule it applies were fixed before.</li>
  </ul>
</section>
<p class="muted" style="font-size:13px">Numbers from <code>runs/s3/W3/w3_summary.json</code> (made by <code>report/w3_analysis.py</code>); write-up in <code>runs/s3/W3/RESULT.md</code>.</p>
</main>
<div id="tip" hidden></div>
<script>
const tip = document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el => {{
  el.addEventListener('pointerenter', () => {{ tip.textContent = el.dataset.tip; tip.hidden = false; }});
  el.addEventListener('pointermove', e => {{ tip.style.left = Math.min(e.clientX + 12, innerWidth - 290) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }});
  el.addEventListener('pointerleave', () => {{ tip.hidden = true; }});
}});
</script>
"""
open(OUT, "w").write(html)
print("wrote", OUT, len(html))
