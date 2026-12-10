"""CPU check for Wave 2d: on a saved GPTQ start (real model, first layers), the ticker's start with the full carry
range (s2h_rl.py --leftover trim) and P5's round-to-nearest start on the same matrices: carry ties (k = +-L), and the
share of 4-bit values that re-rounding the start would move."""
import glob, json, sys, torch
from safetensors import safe_open
sys.argv, start, out = ["x"], sys.argv[1], sys.argv[2]
import s2h_rl as m
L = 127
gen = torch.Generator().manual_seed(1)
d = torch.load(start)
files = glob.glob(f"{__import__('os').path.expanduser('~')}/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/*.safetensors")
orig = {}
for f in files:
    with safe_open(f, "pt") as h:
        for k in h.keys():
            orig[k] = (f, k)
def load(n):
    for k in (n, n.replace("model.", "model.language_model.", 1)):
        if k in orig:
            with safe_open(orig[k][0], "pt") as h:
                return h.get_tensor(k).float()
    raise KeyError(n)
res = {}
for name in ("gptq_trim", "rtn"):
    ties = rr = tot = moved = 0
    for n, q in d["q"].items():
        if n not in d["corrected"] or torch.equal(d["corrected"][n], q):
            continue  # only the matrices GPTQ rounded (the first layers)
        if name == "gptq_trim":
            w0, c0 = q.float(), d["corrected"][n].float()
            x, s, _ = m.quant_f8(w0)
            r = c0.view_as(x) / s - x
            up, dn = m.side_gaps(x)
            r = torch.maximum(torch.minimum(r, 0.5 * up), -0.5 * dn)
            r = torch.where(x.abs() == x.abs().amax(-1, keepdim=True), torch.zeros_like(r), r)
            k, _ = m.carry_code_v(r, x, L, gen)
        else:
            w = load(n)
            x, s, _ = m.quant_f8(w)
            k = m.carry_code((w.view_as(x) / s - x), x, L, gen)
        up, dn = m.side_gaps(x)
        kf = k.float()
        fine = (x * s + kf / (2 * L) * torch.where(kf > 0, up, dn) * s).view(x.size(0), -1)
        xr, _, _ = m.quant_f8(fine)
        ties += int((k.abs() == L).sum()); rr += int((xr != x).sum()); tot += x.numel()
    res[name] = dict(values=tot, share_carry_ties=ties / tot, share_rerounded=rr / tot)
print(json.dumps(res, indent=1)); json.dump(res, open(out, "w"), indent=1)
