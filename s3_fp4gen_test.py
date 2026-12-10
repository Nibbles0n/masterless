"""W3k (STAGE2_PLAN.md): do real 4-bit kernels run our 4-bit Qwen3.5-4B in vLLM, with the trainer's numbers, how fast,
and how fast can the weights be refreshed in place after a training step?

Two stages, each one command, run by runs/s3/jobs/jobW3k.sh:

  python s3_fp4gen_test.py prep --dir /content/fp4t --out runs/s3/W3k
      Rounds every decoder matrix to nearest in s3_rl.py's 4-bit format (E2M1 values, FP8 block scales per 16 inputs,
      one fp32 scale g), with one g shared by the matrices vLLM fuses into one (q/k/v, gate/up, in_proj_qkv/z,
      in_proj_b/a). Set A is that start; set B moves 1% of the 4-bit values one step and 0.5% of the block scales one
      FP8 step (a stand-in for a training step). Writes three checkpoints (bf16 values, W4A16, W4A4), the two sets in
      the trainer's packed form (sets.pt), and the trainer's log-probabilities of 16 fixed texts under A and B (the
      Hugging Face model holding the same values in 16 bits).

  python s3_fp4gen_test.py gen --mode {bf16,w4a16,w4a4} --dir /content/fp4t --out runs/s3/W3k
      One vLLM in this process: load time and kernel, log-probabilities against the trainer's, a step's worth of MATH
      answers, a fixed-length speed test, 100 MATH-500 problems greedy, and an in-place refresh A -> B -> A, timed.

The checkpoint format is NVIDIA ModelOpt's NVFP4 (as published 4-bit Qwen3.5-4B checkpoints): weight uint8 (out, in/2),
two values per byte, the even column in the low 4 bits, each 4 bits = sign (bit 3) and the index of the magnitude in
{0, 0.5, 1, 1.5, 2, 3, 4, 6}; weight_scale FP8 E4M3 (out, in/16); weight_scale_2 = g (fp32, a 0-dim tensor); for W4A4
also input_scale = largest |layer input| seen / (6 * 448). Our values are x * r8 * g, the same as the kernel's.
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # vLLM in this process, so the model can be reached
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3_rl as S  # noqa: E402  (the trainer's quantizer, packing, data and answer check: the very same functions)

FUSED = [("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("in_proj_qkv", "in_proj_z"), ("in_proj_b", "in_proj_a")]
IGNORE = ["lm_head", "model.visual*", "mtp*"]  # kept in 16 bits, as the trainer keeps them
N_TEXTS, TEXT_MAX = 16, 1024


# ---------------------------------------------------------------- format

def _nibble_lut():
    """GRID index (s3_rl.pack_codes: 0..14 for -6..6) -> ModelOpt's 4 bits (sign << 3 | magnitude index)."""
    lut = torch.zeros(16, dtype=torch.uint8)
    for i in range(15):
        lut[i] = (8 | (7 - i)) if i < 7 else (i - 7)
    b = torch.arange(256)
    return (lut[b & 15] | (lut[b >> 4] << 4)).to(torch.uint8)


BYTE_LUT = _nibble_lut()
E2M1_SIGNED = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def to_modelopt(codes, r8, g, shape):
    """The trainer's packed matrix -> (weight uint8 (out, in/2), weight_scale fp8 (out, in/16), weight_scale_2)."""
    lut = BYTE_LUT.to(codes.device)
    return (lut[codes.long()].view(shape[0], shape[1] // 2), r8.reshape(shape[0], shape[1] // S.BLOCK),
            g.reshape(()).float())


def modelopt_dense(w, ws, g):
    """Read a ModelOpt NVFP4 matrix back to fp32 values, as vLLM's reference code does (check of to_modelopt)."""
    t = E2M1_SIGNED.to(w.device)
    v = torch.stack([t[(w & 15).long()], t[(w >> 4).long()]], -1).reshape(w.size(0), -1)
    return (v.view(w.size(0), -1, S.BLOCK) * (ws.float() * g).unsqueeze(-1)).view(w.size(0), -1)


def dense(codes, r8, g, shape):
    return (S.unpack_codes(codes, (shape[0], -1, S.BLOCK)) * (r8.float() * g)).view(shape)


def fused_groups(names):
    """Checkpoint names of decoder matrices -> list of groups that vLLM fuses (one g each)."""
    have, seen, out = set(names), set(), []
    for n in names:
        if n in seen:
            continue
        parent, leaf, _ = n.rsplit(".", 2)
        grp = [n]
        for f in FUSED:
            if leaf in f:
                m = [f"{parent}.{x}.weight" for x in f]
                if all(x in have for x in m):
                    grp = m
                break
        out.append(grp)
        seen.update(grp)
    return out


def quant_group(ws):
    """fp32 matrices (out_i, in) sharing g -> [(codes, r8, g)] in the trainer's packed form (s3_rl.quant_f8_parts on
    the matrices stacked along the output dimension, then split)."""
    x, r8, g, fl = S.quant_f8_parts(torch.cat(ws, 0))
    out, i = [], 0
    for w in ws:
        n = w.size(0)
        out.append((S.pack_codes(x[i:i + n]), r8[i:i + n].contiguous(), g.reshape(())))
        i += n
    return out, int(fl)


def perturb(codes, r8, gen, p_code=0.01, p_scale=0.005):
    """Set B: p_code of the 4-bit values moved one step on the grid (at random up or down, kept in -6..6), p_scale of
    the block scales moved one FP8 step up (never past 448)."""
    idx = torch.stack([codes & 15, codes >> 4], -1).reshape(-1).to(torch.int16)
    m = torch.rand(idx.shape, generator=gen, device=idx.device) < p_code
    step = torch.where(torch.rand(idx.shape, generator=gen, device=idx.device) < 0.5, -1, 1).to(torch.int16)
    idx = (idx + m * step).clamp(0, 14).to(torch.uint8)
    c = idx[0::2] | (idx[1::2] << 4)
    r = r8.view(torch.uint8).clone()
    mm = (torch.rand(r.shape, generator=gen, device=r.device) < p_scale) & (r < 0x7E)
    r[mm] += 1
    return c, r.view(torch.float8_e4m3fn), int(m.sum()), int(mm.sum())


# ---------------------------------------------------------------- data

def texts(tok, n=N_TEXTS):
    """n MATH training problems as prompt + reference solution, cut at TEXT_MAX tokens (fixed: the first n with a
    solution of 150+ characters)."""
    import pyarrow.parquet as pq
    S.TASK = "math"
    rows = pq.read_table(S.fetch(S.MATH_TRAIN_URL, "math_train.parquet")).to_pylist()
    out = []
    for r in rows:
        if len(r["solution"]) < 150:
            continue
        p = tok(S.build_prompt(tok, r["problem"]), add_special_tokens=False)["input_ids"]
        s = tok(r["solution"], add_special_tokens=False)["input_ids"]
        out.append(dict(ids=(p + s)[:TEXT_MAX], prompt_len=len(p)))
        if len(out) == n:
            break
    return out


@torch.no_grad()
def hf_logprobs(model, seqs):
    """Per text, the log-probability of each token after the first (fp32 from bf16 logits), as the trainer's."""
    out = []
    W = model.get_output_embeddings().weight
    for s in seqs:
        ids = torch.tensor([s["ids"]], device="cuda")
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
        lp = []
        for i in range(0, h.size(0), 256):
            logits = (h[i:i + 256] @ W.T).float()
            t = ids[0, 1:][i:i + 256]
            lp.append(logits.gather(-1, t[:, None])[:, 0] - torch.logsumexp(logits, -1))
        out.append(torch.cat(lp).cpu())
    return out


# ---------------------------------------------------------------- prep

def prep(args):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    snap = snapshot_download(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    params = {S.ckpt_name(n): p for n, p in model.named_parameters() if S.is_decoder_matrix(n, p)}
    names = list(params)
    groups = fused_groups(names)
    info = dict(model=args.model, matrices=len(names), groups=len(groups),
                weights=sum(params[n].numel() for n in names), load_s=round(time.time() - t0, 1))

    # sets A (round to nearest, shared g per fused group) and B (A moved a little), in the trainer's packed form
    t = time.time()
    gen = torch.Generator(device="cuda").manual_seed(1)
    A, B, floored, moved, scaled, maxerr = {}, {}, 0, 0, 0, 0.0
    for grp in groups:
        q, fl = quant_group([params[n].detach().float() for n in grp])
        floored += fl
        for n, (c, r8, g) in zip(grp, q):
            shape = tuple(params[n].shape)
            A[n] = (c, r8, g, shape)
            cb, r8b, m1, m2 = perturb(c, r8, gen)
            B[n] = (cb, r8b, g, shape)
            moved += m1
            scaled += m2
            if len(A) <= 8 or n.endswith("layers.31.mlp.down_proj.weight"):  # the ModelOpt form reads back the same
                w, ws, gg = to_modelopt(c, r8, g, shape)
                maxerr = max(maxerr, float((modelopt_dense(w, ws, gg) - dense(c, r8, g, shape)).abs().max()))
    shared_g = sum(len(g) > 1 for g in groups)
    info.update(quant_s=round(time.time() - t, 1), floored_blocks=floored, fused_groups_shared_g=shared_g,
                b_values_moved=moved, b_values_moved_share=round(moved / info["weights"], 5), b_scales_moved=scaled,
                modelopt_readback_max_err=maxerr)
    print("quantized", info, flush=True)

    # the trainer's log-probabilities under A and B; activation ranges under A (for W4A4's input_scale)
    seqs = texts(tok)
    amax = {}
    hooks = []
    for n, mod in model.named_modules():
        cn = S.ckpt_name(n) + ".weight"
        if cn in A:
            hooks.append(mod.register_forward_pre_hook(
                lambda m, inp, cn=cn: amax.__setitem__(cn, max(amax.get(cn, 0.0), float(inp[0].abs().amax())))))
    for n in names:
        params[n].data.copy_(dense(*A[n]).to(torch.bfloat16))
    t = time.time()
    refA = hf_logprobs(model, seqs)
    info["hf_logprob_s"] = round(time.time() - t, 1)
    for h in hooks:
        h.remove()
    for n in names:
        params[n].data.copy_(dense(*B[n]).to(torch.bfloat16))
    refB = hf_logprobs(model, seqs)
    info["hf_A_vs_B_mean_abs"] = round(float(torch.cat([(a - b).abs() for a, b in zip(refA, refB)]).mean()), 6)
    torch.save(dict(seqs=seqs, refA=refA, refB=refB, amax=amax), os.path.join(args.dir, "ref.pt"))
    torch.save(dict(A={n: tuple(x.cpu() if torch.is_tensor(x) else x for x in v) for n, v in A.items()},
                    B={n: tuple(x.cpu() if torch.is_tensor(x) else x for x in v) for n, v in B.items()},
                    order=names), os.path.join(args.dir, "sets.pt"))
    del model, params
    torch.cuda.empty_cache()

    # three checkpoints with the original's other tensors and files
    t = time.time()
    cfg = json.load(open(os.path.join(snap, "config.json")))
    for mode in ("bf16", "w4a16", "w4a4"):
        d = os.path.join(args.dir, mode)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(snap):
            if not f.endswith(".safetensors") and f not in ("model.safetensors.index.json", "config.json"):
                shutil.copy(os.path.join(snap, f), os.path.join(d, f))
        c = dict(cfg)
        if mode != "bf16":
            c["quantization_config"] = dict(quant_method="modelopt", group_size=16, ignore=IGNORE,
                                            quant_algo="NVFP4" if mode == "w4a4" else "W4A16_NVFP4")
        json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=2)
        for k, f in enumerate(sorted(glob.glob(os.path.join(snap, "*.safetensors")))):
            out = {}
            with safe_open(f, "pt") as fh:
                for n in fh.keys():
                    if n not in A:
                        out[n] = fh.get_tensor(n)
                        continue
                    c8, r8, g, shape = A[n]
                    if mode == "bf16":
                        out[n] = dense(c8, r8, g, shape).to(torch.bfloat16).cpu()
                        continue
                    w, ws, gg = to_modelopt(c8, r8, g, shape)
                    base = n[:-len(".weight")]
                    out[n], out[base + ".weight_scale"], out[base + ".weight_scale_2"] = w.cpu(), ws.cpu(), gg.cpu()
                    if mode == "w4a4":
                        out[base + ".input_scale"] = torch.tensor(max(amax[n], 1e-6) / (6 * 448), dtype=torch.float32)
            save_file(out, os.path.join(d, f"model-{k + 1:05d}.safetensors"), metadata={"format": "pt"})
        info[f"{mode}_gb"] = round(sum(os.path.getsize(x) for x in glob.glob(os.path.join(d, "*.safetensors"))) / 1e9, 2)
    info["write_s"] = round(time.time() - t, 1)
    info["prep_s"] = round(time.time() - t0, 1)
    json.dump(info, open(os.path.join(args.out, "prep.json"), "w"), indent=1)
    print("PREP", json.dumps(info), flush=True)


# ---------------------------------------------------------------- gen

def model_runner(llm):
    for path in ("llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner",
                 "llm_engine.model_executor.driver_worker.worker.model_runner"):
        obj = llm
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    return None


def layer_order(n):
    m = re.search(r"layers\.(\d+)\.", n)
    return (int(m.group(1)) if m else -1, n)


def ckpt_iter(sets, which, mode, amax):
    """The set's matrices in checkpoint form, layer by layer (the trainer's packed codes turned into the kernel's
    checkpoint format on the GPU here: one byte lookup per byte)."""
    for n in sorted(sets[which], key=layer_order):
        c, r8, g, shape = sets[which][n]
        if mode == "bf16":
            yield n, dense(c, r8, g, shape).to(torch.bfloat16)
            continue
        w, ws, gg = to_modelopt(c, r8, g, shape)
        base = n[:-len(".weight")]
        yield n, w
        yield base + ".weight_scale", ws
        yield base + ".weight_scale_2", gg
        if mode == "w4a4":
            yield base + ".input_scale", torch.tensor(max(amax[n], 1e-6) / (6 * 448), dtype=torch.float32, device="cuda")


def vllm_logprobs(llm, seqs):
    from vllm import SamplingParams
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
    outs = llm.generate([{"prompt_token_ids": s["ids"]} for s in seqs], sp, use_tqdm=False)
    res = []
    for s, o in zip(seqs, outs):
        res.append(torch.tensor([d[t].logprob for d, t in zip(o.prompt_logprobs[1:], s["ids"][1:])]))
    return res


def diff(a, b):
    d = torch.cat([(x - y).abs() for x, y in zip(a, b)])
    return dict(mean_abs=round(float(d.mean()), 6), p99_abs=round(float(d.quantile(0.99)), 5),
                max_abs=round(float(d.max()), 5), n=d.numel())


def gen(args):
    from vllm import LLM, SamplingParams
    S.TASK = "math"
    torch.manual_seed(1)
    res = dict(mode=args.mode, gpu=torch.cuda.get_device_name(0))
    d = os.path.join(args.dir, args.mode)
    t = time.time()
    kw = dict(model=d, dtype="bfloat16", gpu_memory_utilization=args.mem, max_model_len=3072, max_num_seqs=256, seed=1,
              enable_prefix_caching=False, generation_config="vllm")
    try:
        llm = LLM(**kw, language_model_only=True)
    except TypeError:
        llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})
    torch.cuda.synchronize()
    res["load_s"] = round(time.time() - t, 1)
    runner = model_runner(llm)
    model = runner.get_model() if runner is not None else None
    if model is not None:
        for n, mod in model.named_modules():
            if n.endswith("layers.0.mlp.gate_up_proj"):
                qm = getattr(mod, "quant_method", None)
                res["layer0_gate_up"] = dict(quant_method=type(qm).__name__,
                                             parts={k: type(v).__name__ for k, v in vars(qm).items()} if qm else None,
                                             params={k: [str(p.dtype), list(p.shape)] for k, p in mod.named_parameters()})
                break
        res["model_weight_gb"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9, 3)
    tok = llm.get_tokenizer()
    eos = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
    ref = torch.load(os.path.join(args.dir, "ref.pt"))
    seqs = ref["seqs"]

    # same model?
    lpA = vllm_logprobs(llm, seqs)
    res["vs_trainer_A"] = diff(lpA, ref["refA"])
    print("vs trainer A", res["vs_trainer_A"], flush=True)

    # a step's worth of answers, then fixed length
    train = S.load_math("train")
    g = torch.Generator().manual_seed(1)
    qs = [train[i] for i in torch.randperm(len(train), generator=g)[:32].tolist()]
    prompts = [{"prompt_token_ids": tok(S.build_prompt(tok, x["q"]), add_special_tokens=False)["input_ids"]} for x in qs]
    sp = SamplingParams(n=8, temperature=1.0, top_p=1.0, max_tokens=1536, stop_token_ids=eos, detokenize=False, seed=1)
    t = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.time() - t
    lens = [len(c.token_ids) for o in outs for c in o.outputs]
    right = [S.reward(tok.decode(c.token_ids, skip_special_tokens=True), x["gold"]) for o, x in zip(outs, qs)
             for c in o.outputs]
    res["step"] = dict(s=round(dt, 2), answers=len(lens), tokens=sum(lens), tok_per_s=round(sum(lens) / dt),
                       mean_len=round(sum(lens) / len(lens), 1), truncated=round(sum(x >= 1536 for x in lens) / len(lens), 4),
                       reward=round(sum(right) / len(right), 4))
    print("step", res["step"], flush=True)
    sp = SamplingParams(n=8, temperature=1.0, max_tokens=1024, ignore_eos=True, detokenize=False, seed=2)
    for k in range(2):  # twice: the second is the number used
        t = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t
    ntok = sum(len(c.token_ids) for o in outs for c in o.outputs)
    res["fixed"] = dict(s=round(dt, 2), tokens=ntok, tok_per_s=round(ntok / dt))
    print("fixed", res["fixed"], flush=True)

    # exam: the first 100 MATH-500 problems, greedy
    test = S.load_math("test")[:args.exam]
    tp = [tok(S.build_prompt(tok, x["q"]), add_special_tokens=False)["input_ids"] for x in test]
    t = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in tp],
                        SamplingParams(temperature=0.0, max_tokens=2048, stop_token_ids=eos, detokenize=False),
                        use_tqdm=False)
    corr = [int(S.reward(tok.decode(o.outputs[0].token_ids, skip_special_tokens=True), x["gold"])) for o, x in zip(outs, test)]
    acc = sum(corr) / len(corr)
    res["exam"] = dict(acc=round(acc, 4), se=round((acc * (1 - acc) / len(corr)) ** 0.5, 4), n=len(corr),
                       s=round(time.time() - t, 1), correct="".join(map(str, corr)),
                       mean_len=round(sum(len(o.outputs[0].token_ids) for o in outs) / len(outs), 1))
    print("exam", res["exam"], flush=True)

    # in-place refresh A -> B -> A
    sets = torch.load(os.path.join(args.dir, "sets.pt"))
    sets = {w: {n: (c.cuda(), r.cuda(), gg.cuda(), shape) for n, (c, r, gg, shape) in sets[w].items()} for w in ("A", "B")}
    torch.cuda.synchronize()
    t = time.time()
    for _ in ckpt_iter(sets, "B", args.mode, ref["amax"]):
        pass
    torch.cuda.synchronize()
    res["convert_only_s"] = round(time.time() - t, 3)
    rf = {}
    if runner is None:
        rf["error"] = "model runner not reachable"
    else:
        for which, key in (("B", "to_B"), ("A", "back_to_A")):
            try:
                torch.cuda.synchronize()
                t = time.time()
                runner.reload_weights(weights_iterator=ckpt_iter(sets, which, args.mode, ref["amax"]),
                                      is_checkpoint_format=True)
                torch.cuda.synchronize()
                rf[key + "_s"] = round(time.time() - t, 3)
                lp = vllm_logprobs(llm, seqs)
                if which == "B":
                    rf["vs_trainer_B"] = diff(lp, ref["refB"])
                    rf["B_vs_A_moved"] = diff(lp, lpA)
                else:
                    rf["back_to_A_vs_first_A"] = diff(lp, lpA)
            except Exception as e:  # noqa: BLE001  (recorded, the other measurements stand)
                rf[key + "_error"] = f"{type(e).__name__}: {e}"[:500]
                break
        if args.mode == "bf16" and "back_to_A_s" in rf:  # s3_rl.py's present path: copy bf16 values in
            torch.cuda.synchronize()
            t = time.time()
            model.load_weights(ckpt_iter(sets, "B", "bf16", None))
            torch.cuda.synchronize()
            rf["s3_copy_to_B_s"] = round(time.time() - t, 3)
            rf["s3_copy_vs_trainer_B"] = diff(vllm_logprobs(llm, seqs), ref["refB"])
    res["refresh"] = rf
    print("refresh", rf, flush=True)
    res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, f"w3k_{args.mode}.json"), "w"), indent=1)
    torch.save(dict(lpA=lpA), os.path.join(args.dir, f"lp_{args.mode}.pt"))
    print("DONE", args.mode, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prep", "gen"))
    ap.add_argument("--mode", choices=("bf16", "w4a16", "w4a4"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--dir", default="/content/fp4t")
    ap.add_argument("--out", default="runs/s3/W3k")
    ap.add_argument("--mem", type=float, default=0.8, help="vLLM's share of GPU memory")
    ap.add_argument("--exam", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)
    prep(args) if args.stage == "prep" else gen(args)


if __name__ == "__main__":
    main()
