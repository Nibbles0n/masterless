"""Wave 3g (STAGE2_PLAN.md, Wave 3g): the GPTQ start for the ticker at 4B. A copy of s3_gptq_math.py; the changes are:
  --weights is optional: without it, the pretrained model (--model) is rounded as loaded.
  gptq() also returns each value GPTQ rounded (the "corrected value": the column after the corrections for earlier
          columns' errors, just before q = rtn_codes(w / s) * s; s3_gptq_math.py discarded it).
  --save-start F  writes {"q": {name: the GPTQ values after the projection onto the format's rule (fp32)},
          "corrected": {name: the corrected values (fp32)}} for exactly the decoder matrices, as s2g_gptq_qwen.py
          --save-start did for Wave 2d; s3e_rl.py --start gptq --start-file F --leftover trim reads it (the ticker's
          carry = corrected - q, trimmed as Wave 2d). The leftover is measured against the projected scales.
  Determinism: CUBLAS_WORKSPACE_CONFIG=:4096:8 and torch.use_deterministic_algorithms(True, warn_only=True), so the
          start built on each run's machine is the same; the SHA-256 of the start's contents (for each matrix in name
          order: its name, its q bytes, its corrected bytes) goes to the output JSON ("start_sha256") and to F.sha256.
          The launcher compares the three runs' hashes.
  The trainer's functions come from s3e_rl.py (the script the runs train with). Outputs: study "W3g".
The rest of this docstring is s3_gptq_math.py's.

Wave 3 (STAGE2_PLAN.md, Wave 3): the 16-bit arm's trained weights rounded to the paper's 4-bit format, and both
roundings scored on MATH-500 by the same 4-bit kernel and exam as the 4-bit arms. Adapted from s2g_gptq_qwen.py
(the GPTQ arithmetic is the same); the trainer's own functions come from s3d_rl.py.

  Format: as s3d_rl.py's 4-bit arms: E2M1 values, FP8 E4M3 block scales per 16, one fp32 scale g per matrix, and the
          matrices vLLM fuses into one (q/k/v, gate/up, in_proj_qkv/z, in_proj_b/a) sharing one g (s3b).
  rtn_f8:  every decoder matrix of the trained model rounded to nearest in that format (what the trainer's start is
          for the original weights: quant_f8_parts_g with the group's g).
  gptq_f8: GPTQ (Frantar et al., 2023), layer by layer, 1% damping, columns in natural order, blocks of 128; each
          matrix's input statistics from --calib MATH training problems with their reference solutions in the chat
          format the RL prompts use, run through the model whose earlier layers are already rounded. A block's FP8
          scale is set from the error-updated weights when GPTQ reaches it, under the group's g fixed before GPTQ
          (from the trained weights). After a layer is rounded, each fused group is projected onto the format's own
          rule with one g taken over the rounded group (quant_f8_parts_g), so the result is exactly what the vLLM
          checkpoint holds; the share of values the projection moves is logged.
  Exam:   vLLM with the W4A16 NVFP4 kernel (s3d_rl.VLLM4Gen, as the 4-bit arms' generator), started from the original
          weights rounded and refreshed in place with each rounded model (the other weights from the trained model,
          in bf16); greedy, MATH-500, s3d_rl.evaluate, the same token limits as the RL runs.
Run:  python s3_gptq_math.py --weights RUN.pt --out OUT.json          (GPU)
      python s3_gptq_math.py --model TINY --weights RUN.pt --no-eval --threads 2 --out X.json   (CPU check)
"""
import argparse
import json
import math
import os
import re
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # s3f: deterministic cuBLAS (before torch loads)
import hashlib  # noqa: E402

import s3e_rl as p  # noqa: E402  (sets the environment variables vLLM needs before torch loads)
import torch  # noqa: E402

GROUP = p.BLOCK


@torch.no_grad()
def gptq(W, H, g, damp=0.01, blocksize=128):
    """s2g_gptq_qwen.gptq with the matrix scale g given (the fused group's). Returns the rounded W, the corrected
    values (what each column was when it was rounded) and the number of block scales clamped at 2^-9 or 448."""
    clamped = 0
    W = W.clone().float()
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += torch.eye(H.shape[0], device=H.device) * damp * torch.diag(H).mean()
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    C = torch.zeros_like(W)  # s3f: the corrected values
    for i1 in range(0, W.shape[1], blocksize):
        i2 = min(i1 + blocksize, W.shape[1])
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            if (i1 + i) % GROUP == 0:
                ratio = W1[:, i:i + GROUP].abs().amax(1).clamp_min(1e-12) / 6 / g
                clamped += int(((ratio < 2.0 ** -9) | (ratio > p.FP8_MAX)).sum())
                s = ratio.clamp(2.0 ** -9, p.FP8_MAX).to(torch.float8_e4m3fn).float() * g
            w, d = W1[:, i], Hinv1[i, i]
            C[:, i1 + i] = w
            q = p.rtn_codes((w / s).unsqueeze(-1)).squeeze(-1) * s
            Q[:, i1 + i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, C, clamped


class Stop(Exception):
    pass


def parts_rtn(ws):
    """A fused group's fp32 matrices -> their stored parts (codes, r8, g), rounded to nearest on the group's g."""
    gs = p.group_g(ws)
    return [p.quant_f8_parts_g(w, gs)[:3] for w in ws]


@torch.no_grad()
def gptq_model(model, names, groups, calib, amp, n_layers):
    """GPTQ the decoder matrices of the first n_layers layers in place. Returns {name: parts} for every rounded
    matrix, info, and the start {"q": {name: projected values}, "corrected": {name: corrected values}} (CPU, fp32)."""
    info = dict(values=0, moved_by_projection=0, scales_clamped=0, matrices=0, rel_change_sum=0.0)
    byname = {n: q for q, n in names.items()}
    layer_of = {}
    for n in names.values():
        layer_of.setdefault(int(re.search(r"\.layers\.(\d+)\.", n).group(1)), []).append(n)
    linears = {m.weight: m for m in model.modules() if isinstance(m, torch.nn.Linear)}
    blocks = {int(m.group(1)): mod for name, mod in model.named_modules()
              if (m := re.fullmatch(r".*\.layers\.(\d+)", name)) and int(m.group(1)) in layer_of}
    parts = {}
    start = dict(q={}, corrected={})
    for li in sorted(layer_of)[:n_layers]:
        stats = {n: [None, 0] for n in layer_of[li]}

        def make_hook(n):
            def hook(mod, inp):
                a = inp[0].reshape(-1, inp[0].shape[-1]).float()
                with torch.autocast(a.device.type, enabled=False):
                    stats[n][0] = a.T @ a if stats[n][0] is None else stats[n][0] + a.T @ a
                stats[n][1] += a.shape[0]
            return hook

        def stop(mod, inp, out):
            raise Stop

        hs = [linears[byname[n]].register_forward_pre_hook(make_hook(n)) for n in layer_of[li]]
        hs.append(blocks[li].register_forward_hook(stop))
        for ids in calib:
            try:
                with amp():
                    model(input_ids=ids.unsqueeze(0))
            except Stop:
                pass
        for h in hs:
            h.remove()
        for grp in [g for g in groups if g[0] in stats]:
            ws = [byname[n].data for n in grp]
            g_pre = p.group_g(ws)
            qs = []
            for n, w in zip(grp, ws):
                H, cnt = stats[n]
                Q, C, cl = gptq(w, H / cnt, g_pre)
                info["scales_clamped"] += cl
                qs.append(Q)
                start["corrected"][n] = C.cpu()
                del C
            for n, w, Q, pr in zip(grp, ws, qs, parts_rtn(qs)):  # projection onto the format's rule, group g
                x, r8, g = pr
                P = (x * (r8.float() * g)).view_as(Q)
                info["moved_by_projection"] += int((P != Q).sum())
                info["values"] += Q.numel()
                info["matrices"] += 1
                info["rel_change_sum"] += float((P - w).norm() / w.norm())
                parts[n] = pr
                start["q"][n] = P.float().cpu()
                w.copy_(P)
        print(f"layer {li}: {len(layer_of[li])} matrices rounded", flush=True)
    return parts, info, start


def start_hash(start):
    """SHA-256 of the start: for each matrix in name order, its name, its q bytes, its corrected bytes."""
    h = hashlib.sha256()
    for n in sorted(start["q"]):
        h.update(n.encode())
        for k in ("q", "corrected"):
            h.update(start[k][n].contiguous().float().numpy().tobytes())
    return h.hexdigest()


def paired(a, b):
    d = [int(x) - int(y) for x, y in zip(a, b)]
    m = sum(d) / len(d)
    return dict(mean=round(m, 5), se=round(math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)), 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--weights", default="", help="trained parameters to round (s3d_rl.py --save); s3f: none = the "
                                                  "pretrained --model as loaded")
    ap.add_argument("--calib", type=int, default=128, help="calibration examples (MATH train)")
    ap.add_argument("--calib-seed", type=int, default=1234)
    ap.add_argument("--calib-max-tokens", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=0, help="round only the first this many layers (checks)")
    ap.add_argument("--eval-max-new-tokens", type=int, default=1536)
    ap.add_argument("--eval-n", type=int, default=0, help="MATH-500 problems to score (0: all 500)")
    ap.add_argument("--max-model-len", type=int, default=2304)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--ckpt-dir", default="/tmp/s3_gptq_nvfp4")
    ap.add_argument("--no-eval", action="store_true", help="rounding only, no vLLM (CPU checks)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-start", default="", help="s3f: write the start ({q, corrected}) here (.pt) and F.sha256")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True, warn_only=True)  # s3f: the same start on every machine
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    adt = torch.bfloat16
    amp = (lambda: torch.autocast(device, dtype=adt))
    t0 = time.time()
    p.TASK = "math"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    eos_ids = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None})
    test = p.load_math("test")
    if args.eval_n:
        test = test[:args.eval_n]
    test_prompts = [tok(p.build_prompt(tok, ex["q"]), add_special_tokens=False)["input_ids"] for ex in test]
    vgen = None
    if not args.no_eval:  # before the model takes memory, as the RL runs
        vargs = types.SimpleNamespace(vllm_dtype="bfloat16", vllm_mem=args.vllm_mem, max_model_len=args.max_model_len,
                                      vllm_max_seqs=256, seed=1, vllm_eager=False, spec_mtp=0, ckpt_dir=args.ckpt_dir)
        vgen = p.VLLM4Gen(args.model, vargs, eos_ids)
    tok, model = p.load_model(args.model, device)
    model.eval()
    params = dict(model.named_parameters())
    loaded = 0
    if args.weights:  # s3f: without --weights, the pretrained model as loaded
        sd = torch.load(args.weights, map_location="cpu")
        with torch.no_grad():
            for n, w in sd.items():
                params[n].copy_(w.to(params[n].device, params[n].dtype))
        loaded = len(sd)
        del sd
    names = {q: n for n, q in model.named_parameters() if p.is_decoder_matrix(n, q)}
    groups = p.fused_groups(list(names.values()))
    lang = [(n, q) for n, q in model.named_parameters() if not n.startswith("model.visual") and not n.startswith("mtp")]

    def weights4(parts):
        """vLLM checkpoint tensors: the 4-bit parts of every decoder matrix, the trained model's other weights."""
        for n, q in lang:
            if n in parts:
                x, r8, g = parts[n]
                w, ws, g2 = p.to_modelopt(p.pack_codes(x), r8, g, tuple(q.shape))
                base = p.ckpt_name(n)[:-len(".weight")]
                yield base + ".weight", w
                yield base + ".weight_scale", ws
                yield base + ".weight_scale_2", g2
            else:
                yield p.ckpt_name(n), q.detach().to(adt)

    out = dict(study="W3g", script="s3f_gptq_start.py", weights=args.weights or None, weights_loaded=loaded, model=args.model,
               format="E2M1, FP8 E4M3 block scales per 16, fp32 g per matrix, one g per fused group",
               calib=args.calib, calib_seed=args.calib_seed, calib_source="MATH train problem + reference solution, chat format",
               damp=0.01, blocksize=128, decoder_matrices=len(names), fused_groups=sum(len(g) > 1 for g in groups),
               gpu=torch.cuda.get_device_name() if device == "cuda" else None, eval_n=len(test),
               eval_max_new_tokens=args.eval_max_new_tokens, exam="vLLM W4A16 NVFP4 (VLLM4Gen), greedy, MATH-500",
               **(vgen.info if vgen is not None else {}))

    def check_parts(parts):
        """the parts are on the format's grid, a fused group has one g, and ModelOpt's layout reads back the values"""
        ok, maxerr = True, 0.0
        for grp in groups:
            if grp[0] not in parts:
                continue
            gs = [parts[n][2] for n in grp]
            ok &= all(float(x) == float(gs[0]) for x in gs)
        for n in list(parts)[:8]:
            x, r8, g = parts[n]
            shape = tuple(params[n].shape)
            ref = (x * (r8.float() * g)).view(shape)
            maxerr = max(maxerr, float((p.modelopt_dense(*p.to_modelopt(p.pack_codes(x), r8, g, shape)) - ref).abs().max()))
        return dict(one_g_per_group=ok, modelopt_readback_max_err=maxerr)

    def score(tag, parts):
        out[tag + "_check"] = check_parts(parts)
        if vgen is None:
            return
        vgen.factory = lambda: weights4(parts)
        t = time.time()
        vgen.load(weights4(parts))
        if device == "cuda":
            torch.cuda.synchronize()
        e = p.evaluate(vgen, tok, test_prompts, test, args.eval_max_new_tokens)
        out[tag] = dict(e, refresh_s=round(time.time() - t - e["eval_s"], 2))
        print(tag, json.dumps({k: v for k, v in e.items() if k != "correct"}), flush=True)

    with torch.no_grad():
        rtn = {}
        for grp in groups:
            for n, pr in zip(grp, parts_rtn([params[n].data for n in grp])):
                rtn[n] = pr
    score("rtn_f8", rtn)
    del rtn

    import pyarrow.parquet as pq
    raw = pq.read_table(p.fetch(p.MATH_TRAIN_URL, "math_train.parquet")).to_pylist()
    g = torch.Generator().manual_seed(args.calib_seed)
    pick = torch.randperm(len(raw), generator=g)[:args.calib].tolist()
    calib = [torch.tensor(tok(p.build_prompt(tok, raw[i]["problem"]) + raw[i]["solution"] + "<|im_end|>",
                              add_special_tokens=False)["input_ids"][:args.calib_max_tokens], device=device)
             for i in pick]
    out["calib_tokens"] = sum(len(c) for c in calib)
    t1 = time.time()
    parts, info, start = gptq_model(model, names, groups, calib, amp, args.layers or 10 ** 9)
    info["rel_change_mean"] = info.pop("rel_change_sum") / max(1, info["matrices"])
    info["share_moved_by_projection"] = info["moved_by_projection"] / max(1, info["values"])
    out.update(gptq_s=round(time.time() - t1, 1), gptq_info=info)
    print(f"GPTQ done in {out['gptq_s']} s: {json.dumps(info)}", flush=True)
    with torch.no_grad():  # matrices GPTQ did not reach (--layers) are rounded to nearest
        for grp in groups:
            if grp[0] not in parts:
                for n, pr in zip(grp, parts_rtn([params[n].data for n in grp])):
                    parts[n] = pr
                    x, r8, g = pr  # s3f: in the start too, with no leftover (corrected = the rounded value)
                    start["q"][n] = (x * (r8.float() * g)).view_as(params[n]).float().cpu()
                    start["corrected"][n] = start["q"][n]
    assert set(start["q"]) == set(start["corrected"]) == set(names.values()), "the start must hold every decoder matrix"
    out["start_matrices"] = len(start["q"])
    out["start_values"] = sum(t.numel() for t in start["q"].values())
    t2 = time.time()
    out["start_sha256"] = start_hash(start)
    out["hash_s"] = round(time.time() - t2, 1)
    print("start sha256", out["start_sha256"], flush=True)
    if args.save_start:
        t2 = time.time()
        os.makedirs(os.path.dirname(os.path.abspath(args.save_start)), exist_ok=True)
        torch.save(start, args.save_start + ".tmp")
        os.replace(args.save_start + ".tmp", args.save_start)
        with open(args.save_start + ".sha256", "w") as f:
            f.write(out["start_sha256"] + "\n")
        out.update(start_file=args.save_start, save_s=round(time.time() - t2, 1),
                   start_file_gb=round(os.path.getsize(args.save_start) / 2 ** 30, 2))
    del start
    score("gptq_f8", parts)
    if vgen is not None:
        out["gptq_minus_rtn_f8"] = paired(out["gptq_f8"]["correct"], out["rtn_f8"]["correct"])
    out["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rtn_f8", "gptq_f8")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
