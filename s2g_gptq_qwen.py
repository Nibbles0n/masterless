"""Wave 2c of STAGE2_PLAN.md: s2_gptq_qwen.py, also saving GPTQ's corrected values. A copy of s2_gptq_qwen.py; the
changes are:
  - gptq() also keeps, for every column, GPTQ's corrected value w (the weight plus the corrections for the errors
    already made in earlier columns) just before it is rounded (q = round_codes(w / s) * s). That is the value GPTQ
    rounded; its leftover w - q is within half a gap of GPTQ's own block scale, apart from values beyond 6 that clip.
  - the leftover info also counts, for s2g_rl.py --leftover trim (same rule: none on each block's largest value,
    each leftover at most (L-1)/2L of its gap for the ticker, L = 127, or 0.4999 for copy4), how many leftovers the
    trim changes and how many codes the trimmed start would re-round (must be 0).
  - after the projection onto quantize_rtn_f8's fixed point (unchanged), the leftovers are measured against the
    projected scales and codes and logged (gptq_info["leftover"]): how many fall outside half a gap of their
    projected code (clipping at +-6 and scale changes), the largest, and how many codes the final format's own
    rule would change if it re-rounded the corrected values with scales recomputed from them (what a step of size 0
    would do to copy4's master).
  - --save-start F writes {"q": {name: projected 4-bit values}, "corrected": {name: corrected values}} (fp32), for
    s2g_rl.py --start gptq (ticker carry = corrected - 4-bit value; copy4 master = corrected).
The 4-bit values themselves are computed exactly as in s2_gptq_qwen.py (the arithmetic is unchanged).

The rest of this docstring is s2_gptq_qwen.py's.

Wave 2 of STAGE2_PLAN.md: GPTQ rounding into the paper's final format (E2M1 values, FP8 E4M3 block scales per 16
under one fp32 scale per matrix, as s2_rl.py --scales fp8 and W1c). A copy of gptq_qwen.py; the changes are:
  - the block scale GPTQ sets when it reaches a block is FP8: absmax / 6 of the block's error-updated weights, divided
    by the matrix's fp32 scale g (fixed before GPTQ from the matrix's own largest block scale / 448), clamped to
    [2^-9, 448], rounded to the nearest E4M3 value, times g; values above 6 clip to 6.
  - after GPTQ rounds a matrix it is projected onto the final format's own rule (s2_rl.quantize_rtn_f8: the scales
    recomputed from the rounded values, the codes re-rounded), so the result is a fixed point of what the ticker and
    copy4 do each step and both arms start from exactly these weights. The share of values the projection moves is
    logged (--no-project skips it, to measure what it costs). Later layers calibrate on the projected earlier layers.
  - --weights F loads trained parameters (s2_rl.py --save, the 16-bit arm (a2)) before anything else; the run then
    scores that model as trained ("float", a check against (a2)'s own final exam), rounded to nearest in the final
    format ("rtn_f8") and GPTQ-rounded in the final format ("gptq_f8"), with the same calibration set as P5.
  - --save-start F writes the GPTQ-rounded decoder matrices (fp32 values) for s2_rl.py --start gptq.
  - --baselines also scores round to nearest with fp32 scales (P5's start, a reproduction check: 48.1%).

The rest of this docstring is gptq_qwen.py's.

GPTQ start for P5 (PAPER_PLAN.md, seventh change-log entry): the GSM8K test accuracy of Qwen3.5-0.8B with its decoder
matrices rounded to our 4-bit format by GPTQ (Frantar et al., 2023), against round to nearest (the 4-bit start every P5
4-bit run used) and the float model. A measurement only: no training.

Same format, same matrices and same evaluation as p5_rl.py: E2M1 values with one fp32 scale per 16 inputs (absmax / 6)
on every 2D linear weight inside the decoder layers; greedy answers to all 1,319 test questions from vLLM in bf16, with
the rounded weights copied in as the RL runs did.

GPTQ: layer by layer; each matrix's input statistics come from calibration text run through the model whose earlier
layers are already rounded (the matrices of one layer all see the same, not yet rounded, layer). Calibration: --calib
GSM8K train questions with their reference solutions, in the chat format the RL prompts use, which is GPTQ's best case
for this test. 1% damping, columns in their natural order, blocks of 128 columns, as gptq_paper.py.

Run:  python gptq_qwen.py                       (on the P5 environment, see the top of p5_rl.py)
      python gptq_qwen.py --no-eval --calib 2 --layers 1 --threads 2   (CPU smoke test of the GPTQ part)
Writes runs/paper/GPTQ/qwen_start.json.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's folder off the path
import s2_rl as p5  # noqa: E402  (sets the environment variables vLLM needs before torch loads)
import torch  # noqa: E402

GROUP = p5.BLOCK


def round_codes(x):
    """x already divided by its scale: the nearest signed E2M1 value, clipped to +-6."""
    grid = p5.E2M1.to(x.device)
    idx = torch.bucketize(x.abs().clamp(max=6.0), (grid[1:] + grid[:-1]) / 2)
    return grid[idx] * x.sign()


@torch.no_grad()
def gptq(W, H, damp=0.01, blocksize=128):
    """gptq_qwen.py's GPTQ with FP8 block scales (see the top). Returns the rounded W, its scales, the number of
    block scales clamped at 2^-9 or 448, and the corrected values GPTQ rounded (same shape as W)."""
    g = p5.block_scale(W.float()).amax() / p5.FP8_MAX
    clamped = 0
    W = W.clone().float()
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += torch.eye(H.shape[0], device=H.device) * damp * torch.diag(H).mean()
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    C = torch.zeros_like(W)  # the corrected value of every weight, just before GPTQ rounds it
    scales = torch.zeros(W.shape[0], W.shape[1] // GROUP, device=W.device)
    for i1 in range(0, W.shape[1], blocksize):
        i2 = min(i1 + blocksize, W.shape[1])
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            if (i1 + i) % GROUP == 0:  # the block's scale, from the error-updated weights of its 16 columns, in FP8
                ratio = W1[:, i:i + GROUP].abs().amax(1).clamp_min(1e-12) / 6 / g
                clamped += int(((ratio < 2.0 ** -9) | (ratio > p5.FP8_MAX)).sum())
                s = ratio.clamp(2.0 ** -9, p5.FP8_MAX).to(torch.float8_e4m3fn).float() * g
                scales[:, (i1 + i) // GROUP] = s
            w, d = W1[:, i], Hinv1[i, i]
            C[:, i1 + i] = w
            q = round_codes(w / s) * s
            Q[:, i1 + i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, scales, clamped, C


def check_grid(Q, scales):
    codes = Q.reshape(Q.shape[0], -1, GROUP) / scales.unsqueeze(-1)
    return bool(((codes.abs().unsqueeze(-1) - p5.E2M1.to(Q.device)).abs().amin(-1) < 1e-4).all())


class Stop(Exception):
    pass


@torch.no_grad()
def gptq_model(model, mats, names, calib, amp, n_layers, project=True, corrected=None):
    """Round the decoder matrices of the first n_layers layers in place, in layer order, into the final format
    (projected onto quantize_rtn_f8's fixed point unless project is False). Returns (on grid, relative change per
    matrix, info)."""
    info = dict(values=0, moved_by_projection=0, codes_changed_by_projection=0, scales_clamped=0, matrices=0)
    lo = dict(outside_half_gap=0, beyond_6=0, max_gaps=0.0, mean_abs_gaps_sum=0.0, requant_codes_changed=0,
              requant_codes_changed_clipped=0, trimmed_ticker=0, trimmed_copy4=0, trim_requant_ticker=0,
              trim_requant_copy4=0)
    layer_of = {}
    for p, n in names.items():
        m = re.search(r"\.layers\.(\d+)\.", n)
        layer_of.setdefault(int(m.group(1)), []).append(p)
    linears = {m.weight: (name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    assert all(p in linears for p in mats), "every decoder matrix should be the weight of an nn.Linear"
    blocks = {int(m.group(1)): mod for name, mod in model.named_modules()
              if (m := re.fullmatch(r".*\.layers\.(\d+)", name)) and int(m.group(1)) in layer_of}
    on_grid, err = True, {}
    for li in sorted(layer_of)[:n_layers]:
        stats = {p: [None, 0] for p in layer_of[li]}

        def make_hook(p):
            def hook(mod, inp):
                a = inp[0].reshape(-1, inp[0].shape[-1]).float()
                st = stats[p]
                with torch.autocast(a.device.type, enabled=False):  # the hook runs inside the bf16 autocast
                    st[0] = a.T @ a if st[0] is None else st[0] + a.T @ a
                st[1] += a.shape[0]
            return hook

        def stop(mod, inp, out):
            raise Stop

        hs = [linears[p][1].register_forward_pre_hook(make_hook(p)) for p in layer_of[li]]
        hs.append(blocks[li].register_forward_hook(stop))
        for ids in calib:
            try:
                with amp():
                    model(input_ids=ids.unsqueeze(0))
            except Stop:
                pass
        for h in hs:
            h.remove()
        for p in layer_of[li]:
            H, n = stats[p]
            Q, s, cl, C = gptq(p.data, H / n)
            on_grid &= check_grid(Q, s)
            info["scales_clamped"] += cl
            info["matrices"] += 1
            info["values"] += Q.numel()
            if project:
                x0 = p5.rtn_codes(Q.view(Q.size(0), -1, GROUP) / s.unsqueeze(-1))
                x1, s1, _ = p5.quant_f8(Q)
                P = (x1 * s1).view_as(Q)
                info["moved_by_projection"] += (P != Q).sum().item()
                info["codes_changed_by_projection"] += (x1 != x0).sum().item()
                # a fixed point up to float error: projecting again moves no value by more than 1e-5 of its scale
                P2 = p5.quantize_rtn_f8(P)
                info["not_fixed"] = info.get("not_fixed", 0) + int(
                    ((P2 - P).view_as(x1).abs() > 1e-5 * s1).sum())
                Q = P
            # the leftovers against the 4-bit values actually saved (projected unless --no-project), in gaps on
            # their own side, on the saved values' scales
            x1, s1, _ = p5.quant_f8(Q)
            r = C.view_as(x1) / s1 - x1
            up, dn = p5.side_gaps(x1)
            gaps = (r / torch.where(r > 0, up, dn)).abs()
            lo["outside_half_gap"] += int((gaps > 0.5 + 1e-6).sum())
            lo["beyond_6"] += int(((C.view_as(x1) / s1).abs() > 6).sum())
            lo["max_gaps"] = max(lo["max_gaps"], float(gaps.max()))
            lo["mean_abs_gaps_sum"] += float(gaps.sum())
            xr, _, _ = p5.quant_f8(C)
            lo["requant_codes_changed"] += int((xr != x1).sum())
            lim = (6 * s1).expand_as(x1)  # the same, with the corrected values clipped to the saved block's range
            xr, _, _ = p5.quant_f8(torch.maximum(torch.minimum(C.view_as(x1), lim), -lim).view_as(C))
            lo["requant_codes_changed_clipped"] += int((xr != x1).sum())
            top = x1.abs() == x1.abs().amax(-1, keepdim=True)  # each block's largest value(s)
            for arm, tz in (("ticker", 126 / 254), ("copy4", 0.4999)):  # as s2g_rl.py --leftover trim
                rt = torch.maximum(torch.minimum(r, tz * up), -tz * dn)
                rt = torch.where(top, torch.zeros_like(rt), rt)
                lo[f"trimmed_{arm}"] += int((rt != r).sum())
                xr, _, _ = p5.quant_f8(((x1 + rt) * s1).view_as(C))
                lo[f"trim_requant_{arm}"] += int((xr != x1).sum())
            if corrected is not None:
                corrected[names[p]] = C.float().cpu()
            err[names[p]] = float((Q - p).norm() / p.norm())
            p.data.copy_(Q)
        print(f"layer {li}: {len(layer_of[li])} matrices rounded", flush=True)
    n = max(1, info["values"])
    info["leftover"] = dict(outside_half_gap=lo["outside_half_gap"], share_outside_half_gap=lo["outside_half_gap"] / n,
                            beyond_6=lo["beyond_6"], max_gaps=lo["max_gaps"], mean_abs_gaps=lo["mean_abs_gaps_sum"] / n,
                            requant_codes_changed=lo["requant_codes_changed"],
                            share_requant_codes_changed=lo["requant_codes_changed"] / n,
                            share_requant_codes_changed_clipped=lo["requant_codes_changed_clipped"] / n,
                            share_trimmed_ticker=lo["trimmed_ticker"] / n, share_trimmed_copy4=lo["trimmed_copy4"] / n,
                            trim_requant_ticker=lo["trim_requant_ticker"], trim_requant_copy4=lo["trim_requant_copy4"])
    return on_grid, err, info


def paired(a, b):
    """mean and standard error over the test questions of a - b (per-question 0/1 strings)"""
    d = [int(x) - int(y) for x, y in zip(a, b)]
    m = sum(d) / len(d)
    return dict(mean=round(m, 5), se=round(math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)), 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--calib", type=int, default=128, help="calibration examples (GSM8K train)")
    ap.add_argument("--calib-seed", type=int, default=1234)
    ap.add_argument("--layers", type=int, default=0, help="round only the first this many layers (smoke tests)")
    ap.add_argument("--eval-max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--no-eval", action="store_true", help="GPTQ only, no vLLM (CPU smoke tests)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--weights", default="", help="trained parameters to load first (s2_rl.py --save)")
    ap.add_argument("--save-start", default="", help="write the GPTQ-rounded decoder matrices here (.pt)")
    ap.add_argument("--no-project", action="store_true", help="skip the projection onto quantize_rtn_f8's rule")
    ap.add_argument("--baselines", action="store_true", help="also score round to nearest with fp32 scales")
    ap.add_argument("--no-float", action="store_true", help="do not score the unrounded model")
    ap.add_argument("--out", default=os.path.join(p5.HERE, "runs", "s2", "W2c", "gptq_start.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    adt = torch.bfloat16
    amp = (lambda: torch.autocast(device, dtype=adt))
    t0 = time.time()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    eos_ids = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None})
    test = p5.load_gsm8k("test")
    test_prompts = [tok(p5.build_prompt(tok, ex["q"]), add_special_tokens=False)["input_ids"] for ex in test]
    vgen = None
    if not args.no_eval:  # as p5_rl.py: vLLM before the trainer model takes memory, the same settings
        vargs = types.SimpleNamespace(vllm_dtype="bfloat16", vllm_mem=args.vllm_mem, max_model_len=args.max_model_len,
                                      vllm_max_seqs=256, seed=1, vllm_eager=False)
        vgen = p5.VLLMGen(args.model, vargs, eos_ids)
    tok, model = p5.load_model(args.model, device)
    model.eval()
    loaded = None
    if args.weights:  # the trained model (every trainable parameter), e.g. (a2)'s final weights
        sd = torch.load(args.weights, map_location="cpu")
        params = dict(model.named_parameters())
        with torch.no_grad():
            for n, w in sd.items():
                params[n].copy_(w.to(params[n].device, params[n].dtype))
        loaded = len(sd)
        del sd
        if vgen is not None:  # the generator gets every language-model parameter of the trained model
            vgen.load([(p5.ckpt_name(n), p.detach().to(adt)) for n, p in model.named_parameters()
                       if not n.startswith("model.visual") and not n.startswith("mtp")])
    names = {p: n for n, p in model.named_parameters() if p5.is_decoder_matrix(n, p)}
    mats = list(names)

    out = dict(script="s2g_gptq_qwen.py", format="E2M1, FP8 E4M3 block scales per 16, fp32 scale per matrix",
               weights=args.weights or None, weights_loaded=loaded, projected=not args.no_project, model=args.model, calib=args.calib, calib_seed=args.calib_seed,
               calib_source="GSM8K train question + reference solution, chat format", damp=0.01, blocksize=128,
               decoder_matrices=len(mats), decoder_matrix_weights=sum(p.numel() for p in mats),
               gpu=torch.cuda.get_device_name() if device == "cuda" else None, eval_n=len(test),
               eval_max_new_tokens=args.eval_max_new_tokens,
               logged=dict(float=0.54663, rtn=0.48143,
                           source="runs/paper/P5/p5_*_s1_lr4e-5.json, step-0 eval (A100, bf16)"))

    def score(tag, weights):
        if vgen is None:
            return
        if weights is not None:
            vgen.load([(p5.ckpt_name(names[p]), w.to(adt)) for p, w in weights])
        e = p5.evaluate(vgen, tok, test_prompts, test, args.eval_max_new_tokens)
        out[tag] = e
        print(tag, json.dumps({k: v for k, v in e.items() if k != "correct"}), flush=True)

    if not args.no_float:
        score("float", None)
    if args.baselines:
        score("rtn", [(p, p5.quantize_rtn(p.data)) for p in mats])
    score("rtn_f8", [(p, p5.quantize_rtn_f8(p.data)) for p in mats])

    train = p5.load_gsm8k("train")
    import pyarrow.parquet as pq
    raw = pq.read_table(p5.fetch(p5.GSM_URL.format("train"), "gsm8k_train.parquet")).to_pylist()
    assert len(raw) == len(train)
    g = torch.Generator().manual_seed(args.calib_seed)
    pick = torch.randperm(len(raw), generator=g)[:args.calib].tolist()
    calib = [torch.tensor(tok(p5.build_prompt(tok, raw[i]["question"]) + raw[i]["answer"] + "<|im_end|>",
                              add_special_tokens=False)["input_ids"], device=device) for i in pick]
    out["calib_tokens"] = sum(len(c) for c in calib)
    t1 = time.time()
    corrected = {}  # filled by gptq_model; a matrix GPTQ does not reach (--layers) keeps its own weights
    on_grid, err, info = gptq_model(model, mats, names, calib, amp, args.layers or 10 ** 9, not args.no_project,
                                    corrected)
    out.update(on_grid=on_grid, gptq_s=round(time.time() - t1, 1),
               rel_change_mean=round(sum(err.values()) / len(err), 5), gptq_info=info,
               share_moved_by_projection=info["moved_by_projection"] / max(1, info["values"]),
               share_codes_changed_by_projection=info["codes_changed_by_projection"] / max(1, info["values"]))
    print(f"GPTQ done in {out['gptq_s']} s, on grid {on_grid}, mean relative change {out['rel_change_mean']}",
          flush=True)
    if args.save_start:
        q = {names[p]: p.detach().float().cpu() for p in mats}
        torch.save(dict(q=q, corrected={n: corrected.get(n, w) for n, w in q.items()}), args.save_start)
        del q
    del corrected
    score("gptq_f8", [(p, p.data) for p in mats])

    if vgen is not None:
        if not args.weights and not args.no_float:
            out["reproduced"] = dict(float=abs(out["float"]["acc"] - out["logged"]["float"]) <= 0.005)
            if args.baselines:
                out["reproduced"]["rtn"] = abs(out["rtn"]["acc"] - out["logged"]["rtn"]) <= 0.005
        out["gptq_minus_rtn_f8"] = paired(out["gptq_f8"]["correct"], out["rtn_f8"]["correct"])
        if not args.no_float:
            out["float_minus_gptq_f8"] = paired(out["float"]["correct"], out["gptq_f8"]["correct"])
            out["float_minus_rtn_f8"] = paired(out["float"]["correct"], out["rtn_f8"]["correct"])
    out["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("float", "rtn", "rtn_f8", "gptq_f8")}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
