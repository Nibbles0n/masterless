"""Wave 3g visual report: ~/.venvs/masterless/bin/python report/w3g_report.py  ->  report/w3g_result.html
Reads runs/s3/W3g/w3g_summary.json (report/w3g_analysis.py), runs/s3/W3/w3_summary.json (Wave 3's arms) and
runs/s3/W3g/fleet_summary.json. A copy of report/w3_report.py's look; charts are inline SVG drawn here."""
import json, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
G = json.load(open(os.path.join(ROOT, "runs/s3/W3g/w3g_summary.json")))
W = json.load(open(os.path.join(ROOT, "runs/s3/W3/w3_summary.json")))
F = json.load(open(os.path.join(ROOT, "runs/s3/W3g/fleet_summary.json")))
OUT = os.path.join(ROOT, "report/w3g_result.html")
SEEDS = [1, 2, 3]
L = G["lines"]


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


def ms(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    return m, sd / len(xs) ** 0.5


g_seed = [100 * G["score"][str(s)] for s in SEEDS]
gm, gse = ms(g_seed)
ARMS = [("gptq", "Ticker, GPTQ start", "s1", g_seed, gm, gse),
        ("ticker", "Ticker, Wave 3 start", "mut", W["arms"]["ticker"]["per_seed"], W["arms"]["ticker"]["mean"], W["arms"]["ticker"]["se"]),
        ("copy4", "fp32 copy, Wave 3 start", "s2", W["arms"]["copy4"]["per_seed"], W["arms"]["copy4"]["mean"], W["arms"]["copy4"]["se"]),
        ("float_gptq", "16-bit RL then GPTQ", "s3", W["arms"]["float_gptq"]["per_seed"], W["arms"]["float_gptq"]["mean"], W["arms"]["float_gptq"]["se"])]


# ---- chart 1: exam curve, mean of 3 seeds ----
def mean_curve(curves):
    steps = [st for st, _ in curves[0]]
    return [(st, 100 * sum(c[i][1] for c in curves) / len(curves)) for i, st in enumerate(steps)]


CUR = {"gptq": mean_curve([G["runs"][str(s)]["curve"] for s in SEEDS]),
       "ticker": mean_curve([W["curves"][f"ticker_s{s}"] for s in SEEDS]),
       "copy4": mean_curve([W["curves"][f"copy4_s{s}"] for s in SEEDS]),
       "float": mean_curve([W["curves"][f"float_s{s}"] for s in SEEDS])}
W1, H1, l1, r1, t1, b1 = 680, 330, 48, 170, 16, 40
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
for key, name, slot, wid in [("ticker", "Ticker, Wave 3", "mut", 2), ("copy4", "fp32 copy, Wave 3", "s2", 2),
                             ("float", "16-bit RL", "s3", 2), ("gptq", "Ticker, GPTQ start", "s1", 3)]:
    pts = CUR[key]
    d = " ".join(f"{'M' if i == 0 else 'L'}{x1(st):.1f},{y1(a):.1f}" for i, (st, a) in enumerate(pts))
    g.append(f'<path d="{d}" class="ln" style="stroke:var(--{slot});stroke-width:{wid}"/>')
    for st, a in pts:
        g.append(f'<circle cx="{x1(st):.1f}" cy="{y1(a):.1f}" r="{5 if key == "gptq" else 4}" class="dot" style="fill:var(--{slot})" '
                 f'data-tip="{esc(name)}, step {st}: {a:.1f}% (mean of 3 seeds)"/>')
    ends.append([pts[-1][1], name, slot])
fq = W["arms"]["float_gptq"]["mean"]
g.append(f'<rect x="{x1(200) - 5:.1f}" y="{y1(fq) - 5:.1f}" width="10" height="10" class="dot" '
         f'style="fill:var(--surface);stroke:var(--s3);stroke-width:2" data-tip="16-bit RL after GPTQ rounding to 4 bits: {fq:.1f}%"/>')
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
W2, rowh, l2, r2 = 680, 58, 200, 24
H2 = rowh * len(ARMS) + 44
x2 = lambda a: l2 + (W2 - l2 - r2) * (a - 78) / (88 - 78)
g = []
for v in range(78, 89, 2):
    g.append(f'<line x1="{x2(v):.1f}" x2="{x2(v):.1f}" y1="8" y2="{H2 - 30}" class="grid"/>'
             f'<text x="{x2(v):.1f}" y="{H2 - 12}" class="tick" text-anchor="middle">{v}%</text>')
for i, (key, name, slot, per, m, se) in enumerate(ARMS):
    cy = 8 + rowh * i + rowh / 2
    g.append(f'<text x="0" y="{cy - 2:.1f}" class="lab">{esc(name)}</text>'
             f'<text x="0" y="{cy + 14:.1f}" class="tick">{m:.1f} ± {se:.1f}</text>')
    g.append(f'<line x1="{x2(m - se):.1f}" x2="{x2(m + se):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="err" style="stroke:var(--{slot})"/>'
             f'<line x1="{x2(m):.1f}" x2="{x2(m):.1f}" y1="{cy - 13:.1f}" y2="{cy + 13:.1f}" class="mean" style="stroke:var(--{slot})" '
             f'data-tip="{esc(name)}: mean {m:.2f}%, standard error {se:.2f}"/>')
    for j, (s, a) in enumerate(zip(SEEDS, per)):
        off = [-7, 0, 7][j] if sum(1 for b in per if b == a) > 1 else 0
        g.append(f'<circle cx="{x2(a):.1f}" cy="{cy + off:.1f}" r="5" class="dot" style="fill:var(--{slot})" '
                 f'data-tip="{esc(name)}, seed {s}: {a:.1f}%"/>')
chart2 = f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Final 4-bit exam score per seed">' + "".join(g) + "</svg>"

# ---- chart 3: pass lines ----
LN = [("W3g-A", "vs 16-bit RL then GPTQ"), ("W3g-C", "vs 16-bit RL, unrounded"), ("W3g-S", "vs ticker, Wave 3 start")]
W3, rowh3, l3, r3 = 680, 62, 220, 24
H3 = rowh3 * 3 + 44
x3 = lambda d: l3 + (W3 - l3 - r3) * (d + 6) / 12
g = []
for v in range(-6, 7, 2):
    g.append(f'<line x1="{x3(v):.1f}" x2="{x3(v):.1f}" y1="8" y2="{H3 - 30}" class="{"zero" if v == 0 else "grid"}"/>'
             f'<text x="{x3(v):.1f}" y="{H3 - 12}" class="tick" text-anchor="middle">{v:+d}</text>'.replace('+0<', '0<'))
for i, (k, name) in enumerate(LN):
    r = L[k]; cy = 8 + rowh3 * i + rowh3 / 2
    lo, hi, m, T = r["mean"] - 2 * r["se"], r["mean"] + 2 * r["se"], r["mean"], r["threshold"]
    word = "PASS" if r["passed"] else "FAIL"
    g.append(f'<text x="0" y="{cy - 2:.1f}" class="lab">{k} {esc(name)}</text>'
             f'<text x="0" y="{cy + 14:.1f}" class="tick">low end must be above {T:+d}</text>'.replace("+0<", "0<"))
    g.append(f'<rect x="{x3(-6):.1f}" y="{cy - 16:.1f}" width="{x3(T) - x3(-6):.1f}" height="32" class="failzone"/>')
    g.append(f'<line x1="{x3(T):.1f}" x2="{x3(T):.1f}" y1="{cy - 18:.1f}" y2="{cy + 18:.1f}" class="thr"/>')
    g.append(f'<line x1="{x3(lo):.1f}" x2="{x3(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="err" style="stroke:var(--{"ok" if r["passed"] else "bad"})"/>')
    g.append(f'<circle cx="{x3(m):.1f}" cy="{cy:.1f}" r="5.5" class="dot" style="fill:var(--{"ok" if r["passed"] else "bad"})" '
             f'data-tip="{k}: mean {m:+.2f} points, standard error {r["se"]:.2f}; low end {r["mean_minus_2se"]:+.2f}, needed above {T}: {word}"/>')
    for s, d in zip(SEEDS, r["diffs"]):
        g.append(f'<circle cx="{x3(d):.1f}" cy="{cy - 10:.1f}" r="3" class="seed" data-tip="{k}, seed {s}: {d:+.1f} points"/>')
chart3 = f'<svg viewBox="0 0 {W3} {H3}" role="img" aria-label="Pass lines: differences with their ranges">' + "".join(g) + "</svg>"

# ---- tables and derived numbers ----
rows = "".join(f"<tr><td>{'<b>' if k == 'gptq' else ''}{esc(n)}{'</b>' if k == 'gptq' else ''}</td>"
               + "".join(f"<td>{a:.1f}</td>" for a in per) + f"<td><b>{m:.2f} ± {se:.2f}</b></td></tr>"
               for k, n, _, per, m, se in ARMS)
rows += ("<tr><td>16-bit RL, unrounded</td>" + "".join(f"<td>{a:.1f}</td>" for a in W["arms"]["float"]["per_seed"])
         + f"<td><b>{W['arms']['float']['mean']:.2f} ± {W['arms']['float']['se']:.2f}</b></td></tr>")
lrows = "".join(f"<tr><td>{k}</td><td>{esc(n)}</td><td>{', '.join(f'{d:+.1f}' for d in L[k]['diffs'])}</td>"
                f"<td>{L[k]['mean']:+.2f} ± {L[k]['se']:.2f}</td><td>{L[k]['mean_minus_2se']:+.2f}</td><td>above {L[k]['threshold']}</td>"
                f"<td><span class='pill {'pass' if L[k]['passed'] else 'fail'}'>{'pass' if L[k]['passed'] else 'fail'}</span></td></tr>"
                for k, n in LN)
mrows = "".join(f"<tr><td>Ticker, seed {r[-1]}</td><td>{len(v['attempts'])}</td><td>${sum(a['cost'] for a in v['attempts']):.2f}</td>"
                f"<td>{'exit 7 after step 200 (summary file)' if any(a['rc'] == 7 for a in v['attempts']) else 'finished'}</td></tr>"
                for r, v in F["runs"].items())
c_diff = [a - b for a, b in zip(g_seed, W["arms"]["copy4"]["per_seed"])]
cm, cse = ms(c_diff)
start_g = 100 * sum(G["runs"][str(s)]["acc0"] for s in SEEDS) / 3
ch_g = 100 * sum(G["runs"][str(s)]["changed_mean"] for s in SEEDS) / 3
ch_w = 100 * sum(W["runs"][f"ticker_s{s}"]["changed_mean"] for s in SEEDS) / 3

html = f"""<title>Wave 3g Results</title>
<meta name="claude:search" content="A results report for one round of a machine-learning experiment: a 4-billion-parameter model trained with 4-bit weights from a GPTQ starting point, compared with earlier runs. Charts of exam accuracy over training, final scores per seed, and pass/fail lines, with plain-words captions and a cost table.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap">
<style>
/* VOICE work report, same look as the Wave 3 report
   IDEA a lab result sheet: verdict first, then the curve that carries it
   PICTURE exam score over training, the GPTQ-start ticker in blue against Wave 3's runs
   COLOUR white surface, ink, blue for the new run, orange and green for the references, grey for the old ticker
   TYPE Space Grotesk + Inter
   LAYOUT one reading column, charts at full column width; on a phone charts scroll inside their box */
:root {{ --bg:#f7f8fa; --surface:#ffffff; --fg:#1a1d23; --muted:#5d6470; --line:#dde1e7; --grid:#e8ebf0; --mut:#9aa1ad;
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --bad:#c62f30; --badbg:#fbe9e9; --ok:#0f7a2a; --okbg:#e5f4e8;
  --display:"Space Grotesk",system-ui,sans-serif; --body:Inter,system-ui,sans-serif; --mono:"JetBrains Mono",ui-monospace,monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#14161a; --surface:#1c1f24; --fg:#eceef2; --muted:#9aa1ad;
  --line:#2e333b; --grid:#262a31; --mut:#6b7280; --s1:#338ced; --s2:#e76624; --s3:#00a888; --bad:#f07272; --badbg:#3a1f22; --ok:#4cc46a; --okbg:#1c3324; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#14161a; --surface:#1c1f24; --fg:#eceef2; --muted:#9aa1ad; --line:#2e333b; --grid:#262a31; --mut:#6b7280;
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --bad:#f07272; --badbg:#3a1f22; --ok:#4cc46a; --okbg:#1c3324; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.6 var(--body); }}
main {{ max-width:760px; margin:0 auto; padding-block:32px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px));
  padding-right:max(16px, env(safe-area-inset-right, 0px)); display:flex; flex-direction:column; gap:28px; }}
h1,h2 {{ font-family:var(--display); text-wrap:balance; margin:0; letter-spacing:-0.01em; }}
h1 {{ font-size:2rem; line-height:1.15; }} h2 {{ font-size:1.25rem; }}
p {{ margin:0; max-width:65ch; }} .muted {{ color:var(--muted); }}
.eyebrow {{ font:500 13px/1.3 var(--body); color:var(--muted); }}
section {{ display:flex; flex-direction:column; gap:12px; min-width:0; }}
.verdict {{ background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--s1); border-radius:6px; padding:16px 18px;
  display:flex; flex-direction:column; gap:8px; }}
.pills {{ display:flex; flex-wrap:wrap; gap:6px; }}
.pill {{ display:inline-block; font:600 11px/1 var(--mono); text-transform:uppercase; letter-spacing:.06em; padding:4px 7px; border-radius:4px; }}
.fail {{ color:var(--bad); background:var(--badbg); }} .pass {{ color:var(--ok); background:var(--okbg); }}
.fig {{ background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:14px; overflow-x:auto; }}
.fig svg {{ width:100%; min-width:520px; height:auto; display:block; font-family:var(--body); }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); }}
.legend i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
.grid {{ stroke:var(--grid); stroke-width:1; }} .zero {{ stroke:var(--muted); stroke-width:1; }}
.tick {{ fill:var(--muted); font-size:12px; font-variant-numeric:tabular-nums; }}
.lab {{ fill:var(--fg); font-size:13px; font-weight:500; }}
.ln {{ fill:none; }} .dot {{ stroke:var(--surface); stroke-width:2; cursor:default; }}
.err {{ stroke-width:2.5; stroke-linecap:round; }} .mean {{ stroke-width:3; stroke-linecap:round; }}
.seed {{ fill:var(--muted); }} .thr {{ stroke:var(--bad); stroke-width:2; stroke-dasharray:4 3; }}
.failzone {{ fill:var(--badbg); }}
.tbl {{ overflow-x:auto; }} table {{ border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ font-weight:600; color:var(--muted); font-size:13px; }}
ul {{ margin:0; padding-left:20px; display:flex; flex-direction:column; gap:6px; max-width:65ch; }}
#tip {{ position:fixed; pointer-events:none; background:var(--fg); color:var(--bg); font-size:13px; padding:6px 9px; border-radius:5px;
  max-width:280px; z-index:20; }}
</style>
<main>
<header style="display:flex;flex-direction:column;gap:10px">
  <div class="eyebrow">Stage 2, Wave 3g: Qwen3.5-4B, RL on MATH, ticker from a GPTQ start, 3 seeds</div>
  <h1>A GPTQ start halves the ticker's gap, but not enough to pass</h1>
  <p class="muted">The same 200 steps of reinforcement learning on maths problems as Wave 3, with the same seeds and
  questions. The only change: the ticker started from GPTQ's 4-bit values, with GPTQ's leftover in its carry, instead
  of plain rounding. Every model took the same exam in 4 bits: 500 problems (MATH-500). Finished 2026-12-10, $16.86.</p>
</header>

<div class="verdict">
  <div class="pills"><span class="pill pass">W3g-C pass</span><span class="pill fail">W3g-A fail</span><span class="pill fail">W3g-S fail</span></div>
  <p>The ticker reached <b>{gm:.1f}%</b> (Wave 3: {W['arms']['ticker']['mean']:.1f}%). Its gap to 16-bit RL then GPTQ
  ({fq:.1f}%) shrank from 3.0 to <b>{-L['W3g-A']['mean']:.1f} points</b>. With only three seeds that is still too
  wide for the line, and the gain over Wave 3's ticker is not clear of chance. The decision rule needed a mean of 83.7
  to rerun the fp32 copy from the same start; at {gm:.1f}, <b>4B is reported as it is</b>.</p>
</div>

<section>
  <h2>Ahead from the first exam, then level with Wave 3's gain</h2>
  <p class="muted">Mean of 3 seeds. The square at step 200 is 16-bit RL after rounding to 4 bits with GPTQ. Hover a
  point for its number.</p>
  <div class="legend"><span><i style="background:var(--s1)"></i>Ticker, GPTQ start (this wave)</span><span><i style="background:var(--mut)"></i>Ticker, Wave 3</span><span><i style="background:var(--s2)"></i>fp32 copy, Wave 3</span><span><i style="background:var(--s3)"></i>16-bit RL, Wave 3</span></div>
  <div class="fig">{chart1}</div>
  <p>The GPTQ start scored <b>{start_g:.1f}%</b> before training against 68.8% for plain rounding (the prediction held).
  Both tickers then gained about the same, <b>+{gm - start_g:.1f}</b> and +{W['arms']['ticker']['mean'] - 68.8:.1f}
  points, so the head start is most of the difference at the end.</p>
</section>

<section>
  <h2>Final 4-bit score, every seed</h2>
  <p class="muted">Dots are the three seeds; the tall tick is the mean and the bar is one standard error each side.
  Seed 1 (81.4) pulls the mean down; seeds 2 and 3 are within 2 points of 16-bit RL then GPTQ.</p>
  <div class="fig">{chart2}</div>
  <div class="tbl"><table><thead><tr><th>Method</th><th>Seed 1</th><th>Seed 2</th><th>Seed 3</th><th>Mean ± SE</th></tr></thead><tbody>{rows}</tbody></table></div>
</section>

<section>
  <h2>The pass lines</h2>
  <p class="muted">For each seed, the GPTQ-start ticker's score minus the other method's. A line passes if the mean
  minus two standard errors (the left end of the bar) is right of the dashed red mark. Small grey dots are single seeds.</p>
  <div class="fig">{chart3}</div>
  <div class="tbl"><table><thead><tr><th>Line</th><th>Comparison</th><th>Per seed</th><th>Mean ± SE</th><th>Low end</th><th>Needed</th><th></th></tr></thead><tbody>{lrows}</tbody></table></div>
</section>

<section>
  <h2>Other things measured</h2>
  <ul>
    <li><b>Against the fp32 copy</b> from Wave 3 (plain-rounding start): {', '.join(f'{d:+.1f}' for d in c_diff)}, mean
    {cm:+.1f} ± {cse:.1f}. The ticker from a GPTQ start lands about level with it, but the two started from different
    values, so this is not a like-for-like test.</li>
    <li><b>Same start everywhere:</b> each machine built the GPTQ start itself and all three fingerprints matched. All
    three passed the start check (0 values moved) and the step-1 check.</li>
    <li><b>How much the 4-bit weights move:</b> {ch_g:.2f}% of values per step, against {ch_w:.2f}% for Wave 3's ticker.</li>
    <li><b>Seed 2 crashed after finishing.</b> It trained all 200 steps and took its final exam (83.6%), then the
    trainer crashed while writing its summary file. Step 160 had nothing to learn (every question's answers all right
    or all wrong), so it had no timing, and the average broke. The result counts. The scoring script was changed to say
    so before seed 1 finished, following the plan's rule (only a run that stops before step 200 counts as not learning).</li>
  </ul>
</section>

<section>
  <h2>Money</h2>
  <p>Wave 3g cost <b>$16.86</b> (Vast credit $27.72 → $10.86). My last projection was $16.70, so <b>$0.16 over</b>.
  Spent on Vast in total: $64.35. No machine is running.</p>
  <div class="tbl"><table><thead><tr><th>Run</th><th>Attempts</th><th>Cost</th><th>End</th></tr></thead><tbody>{mrows}</tbody></table></div>
</section>

<section>
  <h2>Not tested</h2>
  <ul>
    <li>The fp32 copy from the same GPTQ start, since the decision rule did not call for it.</li>
    <li>Only 3 seeds: the standard error is itself rough, and one seed moved W3g-A by about a point.</li>
    <li>One task, one model size, one learning rate, 200 steps. The comparison runs are Wave 3's, not rerun.</li>
  </ul>
</section>
<p class="muted" style="font-size:13px">Numbers from <code>runs/s3/W3g/w3g_summary.json</code> (made by <code>report/w3g_analysis.py</code>) and <code>runs/s3/W3/w3_summary.json</code>; write-up in <code>runs/s3/W3g/RESULT.md</code>.</p>
</main>
<div id="tip" hidden></div>
<script>
{{
const tip = document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el => {{
  el.addEventListener('pointerenter', () => {{ tip.textContent = el.dataset.tip; tip.hidden = false; }});
  el.addEventListener('pointermove', e => {{ tip.style.left = Math.min(e.clientX + 12, innerWidth - 290) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }});
  el.addEventListener('pointerleave', () => {{ tip.hidden = true; }});
}});
}}
</script>
"""
open(OUT, "w").write(html)
print("wrote", OUT, len(html))
