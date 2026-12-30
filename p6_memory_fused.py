"""P6 fused benchmark: measure peak GPU memory and step time of fused Triton kernels vs unfused PyTorch.

Extends p6_memory.py (left untouched) with fair fused baselines (`c_fused`, `c_lw_fused`) and fused TickerMuon
(`d_fused`, `d_frozen_fused`), plus CUDA-event timing breakdowns for dequant, momentum, Newton-Schulz, ticker round,
and AdamW8bit.

Setups:
  a               bf16 weights + bf16 grads + fp32 master copy + fp32 AdamW (standard)
  b               float Muon: fp32 weights under bf16 autocast, fp32 Muon + fp32 AdamW
  c               bf16-SR (unfused PyTorch): bf16 weights, 8-bit momentum, AdamW8bit, full grads then step
  c_fused         bf16-SR (fused Triton): Triton 8-bit momentum + sr_sub_bf16 + AdamW8bit
  c_lw            bf16-SR layerwise (unfused PyTorch)
  c_lw_fused      bf16-SR layerwise (fused Triton)
  d               ticker (unfused PyTorch): TickerLinear + TickerMuon + AdamW8bit (backend="torch")
  d_fused         ticker (fused Triton): TickerLinear + TickerMuon + AdamW8bit (backend="triton")
  d_frozen        ticker unfused with 4-bit matrices frozen (no weight grad, no update)
  d_frozen_fused  ticker fused with 4-bit matrices frozen

CPU smoke test:  python p6_memory_fused.py --smoke
Single setup:    python p6_memory_fused.py --setup d_fused --model Qwen/Qwen3.5-0.8B --out raw.jsonl
All setups:      python p6_memory_fused.py --all --out raw.jsonl --summary-out summary.json
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "release"))
import ticker_muon as tm  # noqa: E402

SETUPS = (
    "a", "b",
    "c", "c_fused",
    "c_lw", "c_lw_fused",
    "d", "d_fused",
    "d_frozen", "d_frozen_fused",
)
MUON_LR, REST_LR, BETA = 1e-4, 1e-5, 0.95
CE_CHUNK = 256
CH = 1 << 24


# ---------------------------------------------------------------- model and loss (identical to p6_memory.py)

def load_model(repo, dtype, device, smoke=False):
    from transformers import AutoConfig, AutoModelForCausalLM
    if smoke:
        cfg = AutoConfig.from_pretrained(repo).text_config
        cfg.update(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
                        linear_num_key_heads=2, linear_num_value_heads=2, vocab_size=512,
                        layer_types=["linear_attention"] * 3 + ["full_attention"]))
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype)
    model.config.use_cache = False
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def _ce_chunk(h, W, y):
    return F.cross_entropy(F.linear(h, W).float(), y, reduction="sum")


def loss_fn(model, ids):
    h = model.model(input_ids=ids).last_hidden_state
    H = h.size(-1)
    h, y = h[:, :-1].reshape(-1, H), ids[:, 1:].reshape(-1)
    W = model.lm_head.weight
    total = 0.0
    for i in range(0, y.numel(), CE_CHUNK):
        total = total + checkpoint(_ce_chunk, h[i:i + CE_CHUNK], W, y[i:i + CE_CHUNK], use_reentrant=False)
    return total / y.numel()


def hidden_linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and tm._default_include(n, m)]


# ---------------------------------------------------------------- timing helper

class EventTimer:
    """Collects paired CUDA events without stalling the stream until step end."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.buckets = {}

    def clear(self):
        self.buckets.clear()

    def start(self, name):
        if not self.enabled:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def stop(self, name, ev_start):
        if not self.enabled or ev_start is None:
            return
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_end.record()
        self.buckets.setdefault(name, []).append((ev_start, ev_end))

    def totals_seconds(self):
        return {k: sum(a.elapsed_time(b) for a, b in pairs) / 1000.0 for k, pairs in self.buckets.items()}


# ---------------------------------------------------------------- baseline optimizers

class MasterAdamW:
    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8):
        self.params = [p for p in params if p.requires_grad]
        self.master = [p.detach().float() for p in self.params]
        self.m = [torch.zeros_like(q) for q in self.master]
        self.v = [torch.zeros_like(q) for q in self.master]
        self.lr, self.betas, self.eps, self.t = lr, betas, eps, 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, w, m, v in zip(self.params, self.master, self.m, self.v):
            if p.grad is None:
                continue
            pf, gf, wf, mf, vf = p.view(-1), p.grad.view(-1), w.view(-1), m.view(-1), v.view(-1)
            for a in range(0, pf.numel(), CH):
                b = min(pf.numel(), a + CH)
                g = gf[a:b].float()
                mf[a:b].lerp_(g, 1 - b1)
                vf[a:b].mul_(b2).addcmul_(g, g, value=1 - b2)
                del g
                wf[a:b].addcdiv_(mf[a:b] / bc1, (vf[a:b] / bc2).sqrt_().add_(self.eps), value=-self.lr)
                pf[a:b].copy_(wf[a:b])
            p.grad = None


class FloatAdamW(MasterAdamW):
    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8):
        self.params = [p for p in params if p.requires_grad]
        self.master = [p.data for p in self.params]
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.lr, self.betas, self.eps, self.t = lr, betas, eps, 0


class FloatMuon:
    def __init__(self, params, lr, ns_dtype):
        self.params = list(params)
        self.buf = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.lr, self.ns_dtype = lr, ns_dtype

    @torch.no_grad()
    def step(self):
        for p, buf in zip(self.params, self.buf):
            if p.grad is None:
                continue
            g = p.grad.float()
            buf.lerp_(g, 1 - BETA)
            u = g.lerp(buf, BETA)
            del g
            p.grad = None
            p.add_(tm._orthogonal_update(u, 5, self.ns_dtype), alpha=-self.lr)


class SRMuon:
    """bf16-SR with 8-bit momentum; supports backend='torch' or backend='triton' for fair comparison."""

    def __init__(self, params, lr, ns_dtype, layerwise=False, seed=0, backend="torch", timer=None):
        self.params = list(params)
        self.lr, self.ns_dtype, self.seed, self.t = lr, ns_dtype, seed, 0
        self.backend = backend
        self.timer = timer
        self.state = {}
        for i, p in enumerate(self.params):
            npad = tm._pad128(p.numel())
            self.state[p] = dict(i=i, step=0, q=torch.zeros(npad, dtype=torch.int8, device=p.device),
                                 s=torch.zeros(npad // tm.MBLOCK, device=p.device))
            if layerwise:
                p.register_post_accumulate_grad_hook(self._hook)

    def _hook(self, p):
        self._update(p)

    @torch.no_grad()
    def _update(self, p):
        st = self.state[p]
        st["step"] += 1
        g = p.grad
        p.grad = None
        ev_u = self.timer.start("layer_update") if self.timer else None
        key_m = tm.rng_key(self.seed, st["i"], st["step"], 2)
        key_w = tm.rng_key(self.seed, st["i"], st["step"], 5)
        if tm._use_triton(self.backend, p.device):
            tt = tm._triton_mod()
            u = tt.momentum_int8_update(g, st["q"], st["s"], BETA, True, key_m)
            del g
            upd = tm._orthogonal_update(u, 5, self.ns_dtype)
            del u
            ev_r = self.timer.start("sr_round") if self.timer else None
            tt.sr_sub_bf16(p, upd, self.lr, key_w)
            if self.timer:
                self.timer.stop("sr_round", ev_r)
            del upd
        else:
            u, q, s = tm._momentum(g, st["q"], st["s"], BETA, True, key_m)
            st["q"].copy_(q)
            st["s"].copy_(s)
            del g, q, s
            upd = tm._orthogonal_update(u, 5, self.ns_dtype)
            del u
            ev_r = self.timer.start("sr_round") if self.timer else None
            y = p.float() - self.lr * upd
            p.copy_(tm._sr_to_bf16(y, key_w, 0).view_as(p))
            if self.timer:
                self.timer.stop("sr_round", ev_r)
            del upd, y
        if self.timer:
            self.timer.stop("layer_update", ev_u)

    def step(self):
        for p in self.params:
            if p.grad is not None:
                self._update(p)


# ---------------------------------------------------------------- one setup

def tensor_bytes(ts):
    seen, n = set(), 0
    for t in ts:
        if t is None or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        n += t.numel() * t.element_size()
    return n


def build(setup, repo, device, smoke, timer):
    dtype = torch.float32 if setup == "b" else torch.bfloat16
    model = load_model(repo, dtype, device, smoke)
    ns_dtype = tm._default_ns_dtype(torch.device(device))
    info = {}
    n_params = sum(p.numel() for p in model.parameters())
    hid = hidden_linears(model)
    n_hidden = sum(m.weight.numel() for _, m in hid)
    info.update(params=n_params, hidden_matrix_params=n_hidden, hidden_matrices=len(hid),
                ns_dtype=str(ns_dtype).split(".")[-1])
    opts, ticker = [], None
    backend = "triton" if setup.endswith("_fused") else "torch"
    if setup == "a":
        opts = [MasterAdamW(model.parameters(), REST_LR)]
    elif setup == "b":
        hp = [m.weight for _, m in hid]
        hid_ids = {id(p) for p in hp}
        opts = [FloatMuon(hp, MUON_LR, ns_dtype),
                FloatAdamW([p for p in model.parameters() if id(p) not in hid_ids], REST_LR)]
    elif setup in ("c", "c_fused", "c_lw", "c_lw_fused"):
        hp = [m.weight for _, m in hid]
        hid_ids = {id(p) for p in hp}
        opts = [SRMuon(hp, MUON_LR, ns_dtype, layerwise=setup.startswith("c_lw"), backend=backend, timer=timer),
                tm.AdamW8bit([p for p in model.parameters() if id(p) not in hid_ids], lr=REST_LR, backend=backend)]
    else:
        layers = tm.convert_linears(model, scales="fp8", carry_bits=8, seed=0, backend=backend)
        ticker = tm.TickerMuon(layers, lr=MUON_LR, ns_dtype=ns_dtype, backend=backend)
        if setup.startswith("d_frozen"):
            for m in layers:
                m.trainable = False
        opts = [tm.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=REST_LR, backend=backend)]
        info["ticker_layers"] = len(layers)
    info["backend"] = backend
    return model, opts, ticker, info


def state_tensors(model, opts, ticker):
    ts = list(model.parameters()) + list(model.buffers())
    for o in opts:
        if isinstance(o, MasterAdamW):
            ts += o.master + o.m + o.v
        elif isinstance(o, FloatMuon):
            ts += o.buf
        elif isinstance(o, SRMuon):
            ts += [t for st in o.state.values() for t in (st["q"], st["s"])]
        else:
            ts += [t for st in o.state.values() for t in st.values() if torch.is_tensor(t)]
    return ts


def install_timers(timer):
    """Wrap key functions in ticker_muon / ticker_triton with CUDA-event timers; returns restore()."""
    orig_ns = tm._orthogonal_update
    orig_mom_pt = tm._momentum
    orig_round_pt = tm._ticker_round
    orig_dw = tm.TickerLinear.dense_weight

    def timed_ns(*a, **kw):
        ev = timer.start("newton_schulz")
        out = orig_ns(*a, **kw)
        timer.stop("newton_schulz", ev)
        return out

    def timed_mom_pt(*a, **kw):
        ev = timer.start("momentum")
        out = orig_mom_pt(*a, **kw)
        timer.stop("momentum", ev)
        return out

    def timed_round_pt(*a, **kw):
        ev = timer.start("ticker_round")
        out = orig_round_pt(*a, **kw)
        timer.stop("ticker_round", ev)
        return out

    def timed_dw(self, *a, **kw):
        ev = timer.start("dequant")
        out = orig_dw(self, *a, **kw)
        timer.stop("dequant", ev)
        return out

    tm._orthogonal_update = timed_ns
    tm._momentum = timed_mom_pt
    tm._ticker_round = timed_round_pt
    tm.TickerLinear.dense_weight = timed_dw

    orig_tt = None
    if tm._use_triton("auto", torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        tt = tm._triton_mod()
        orig_tt = (tt, tt.momentum_int8_update, tt.ticker_round_packed)

        def timed_mom_tt(*a, **kw):
            ev = timer.start("momentum")
            out = orig_tt[1](*a, **kw)
            timer.stop("momentum", ev)
            return out

        def timed_round_tt(*a, **kw):
            ev = timer.start("ticker_round")
            out = orig_tt[2](*a, **kw)
            timer.stop("ticker_round", ev)
            return out

        tt.momentum_int8_update = timed_mom_tt
        tt.ticker_round_packed = timed_round_tt

    def restore():
        tm._orthogonal_update = orig_ns
        tm._momentum = orig_mom_pt
        tm._ticker_round = orig_round_pt
        tm.TickerLinear.dense_weight = orig_dw
        if orig_tt is not None:
            orig_tt[0].momentum_int8_update = orig_tt[1]
            orig_tt[0].ticker_round_packed = orig_tt[2]

    return restore


def run_setup(setup, repo, batch, seq, steps, device="cuda", smoke=False):
    cuda = device == "cuda"
    torch.manual_seed(0)
    timer = EventTimer(enabled=cuda)
    t0 = time.time()
    model, opts, ticker, info = build(setup, repo, device, smoke, timer)
    info["build_seconds"] = round(time.time() - t0, 1)
    vocab = model.config.vocab_size
    ids = torch.randint(0, vocab, (batch, seq), generator=torch.Generator().manual_seed(0)).to(device)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    st_bytes = tensor_bytes(state_tensors(model, opts, ticker))
    rec = dict(setup=setup, model=repo, batch=batch, seq=seq, **info,
               steady_state_bytes_counted=st_bytes,
               steady_state_allocated=torch.cuda.memory_allocated() if cuda else None)
    upd_starts = {}
    if ticker is not None and cuda:
        def hook(kind, mod):
            if kind == "start":
                upd_starts[id(mod)] = timer.start("layer_update")
            else:
                timer.stop("layer_update", upd_starts.pop(id(mod), None))
        ticker.update_hook = hook
    restore_timers = install_timers(timer) if cuda else (lambda: None)
    use_amp = setup == "b"
    out = []
    try:
        for step in range(steps):
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            timer.clear()
            t_start = time.perf_counter()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model, ids)
            loss.backward()
            if cuda:
                torch.cuda.synchronize()
            t_bwd = time.perf_counter()
            for o in opts:
                o.step()
            for p in model.parameters():
                p.grad = None
            if cuda:
                torch.cuda.synchronize()
            t_end = time.perf_counter()
            r = dict(step=step + 1, loss=loss.item(), seconds=t_end - t_start,
                     seconds_fwd_bwd=t_bwd - t_start, seconds_after_backward=t_end - t_bwd)
            if cuda:
                r.update(peak=torch.cuda.max_memory_allocated(), before=base,
                         after=torch.cuda.memory_allocated(),
                         reserved_peak=torch.cuda.max_memory_reserved())
                for k, v in timer.totals_seconds().items():
                    r[f"seconds_{k}"] = v
            out.append(r)
            print(json.dumps(r), flush=True)
    finally:
        restore_timers()
    rec["steps"] = out
    if ticker is not None:
        rec["ticker_layer_steps"] = sorted({m.step for m in ticker._modules_by_id.values()})
    if cuda:
        rec["steady_state_allocated_after"] = torch.cuda.memory_allocated()
        rec["gpu"] = torch.cuda.get_device_name()
        rec["cc"] = list(torch.cuda.get_device_capability())
    return rec


# ---------------------------------------------------------------- driver

def env_info():
    import transformers
    d = dict(torch=torch.__version__, transformers=transformers.__version__)
    try:
        import triton
        d["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        d["triton"] = None
    try:
        import fla  # noqa: F401
        d["fla"] = True
    except Exception:  # noqa: BLE001
        d["fla"] = False
    return d


def child(args):
    try:
        rec = run_setup(args.setup, args.model, args.batch, args.seq, args.steps)
        rec["status"] = "ok"
    except torch.cuda.OutOfMemoryError as e:
        rec = dict(setup=args.setup, model=args.model, batch=args.batch, seq=args.seq, status="OOM",
                   error=str(e).split("\n")[0][:300], peak_before_oom=torch.cuda.max_memory_allocated())
    rec["env"] = env_info()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def run_all(args):
    raw = args.out
    os.makedirs(os.path.dirname(os.path.abspath(raw)), exist_ok=True)
    jobs = [(s, args.model) for s in args.setups.split(",") if s]
    if args.setups_2b:
        jobs += [(s, args.model_2b) for s in args.setups_2b.split(",") if s]
    for s, repo in jobs:
        print(f"=== {s} {repo}", flush=True)
        subprocess.run([sys.executable, __file__, "--setup", s, "--model", repo, "--batch", str(args.batch),
                        "--seq", str(args.seq), "--steps", str(args.steps), "--out", raw], check=False)
    if args.summary_out:
        summarize(raw, args.summary_out)


def smoke():
    for s in ("a", "b", "c", "c_lw", "d", "d_frozen"):
        rec = run_setup(s, "Qwen/Qwen3.5-0.8B", 2, 64, 2, device="cpu", smoke=True)
        assert all(math.isfinite(r["loss"]) for r in rec["steps"]), s
        if s == "d":
            assert rec["ticker_layer_steps"] == [2], rec["ticker_layer_steps"]
        print(s, "ok", [round(r["loss"], 4) for r in rec["steps"]], rec["steady_state_bytes_counted"])


def summarize(raw, out_json):
    recs = {}
    for line in open(raw):
        r = json.loads(line)
        recs[(r["model"], r["setup"])] = r
    GiB = 2 ** 30
    rows = {}
    timing_keys = ("layer_update", "newton_schulz", "momentum", "ticker_round", "sr_round", "dequant")
    for (model, setup), r in recs.items():
        row = dict(model=model, setup=setup, status=r["status"], batch=r["batch"], seq=r["seq"])
        if r["status"] == "ok":
            # Step 1 includes Triton JIT compilation / allocator warmup; average over steps 2..n (as in P6).
            later = r["steps"][1:] or r["steps"]
            row.update(
                backend=r.get("backend"),
                ns_dtype=r.get("ns_dtype"),
                params=r["params"],
                hidden_matrix_params=r["hidden_matrix_params"],
                peak_GiB=max(x["peak"] for x in later) / GiB,
                peak_first_step_GiB=r["steps"][0]["peak"] / GiB,
                steady_state_GiB=r["steady_state_allocated"] / GiB,
                steady_state_counted_GiB=r["steady_state_bytes_counted"] / GiB,
                step_seconds=sum(x["seconds"] for x in later) / len(later),
                step_seconds_list=[x["seconds"] for x in later],
                fwd_bwd_seconds=sum(x["seconds_fwd_bwd"] for x in later) / len(later),
                after_backward_seconds=sum(x["seconds_after_backward"] for x in later) / len(later),
                losses=[x["loss"] for x in r["steps"]],
                gpu=r.get("gpu"),
                cc=r.get("cc"),
                env=r.get("env"),
            )
            for tk in timing_keys:
                fk = f"seconds_{tk}"
                if fk in later[0]:
                    row[f"{tk}_seconds"] = sum(x.get(fk, 0.0) for x in later) / len(later)
            if "ticker_layer_steps" in r:
                row["ticker_layer_steps"] = r["ticker_layer_steps"]
        else:
            row.update(error=r.get("error"), peak_before_oom_GiB=r.get("peak_before_oom", 0) / GiB, env=r.get("env"))
        rows[f"{model}|{setup}"] = row

    small = "Qwen/Qwen3.5-0.8B"
    g = lambda s, k: rows.get(f"{small}|{s}", {}).get(k)  # noqa: E731
    gpu_name = next((r["gpu"] for r in rows.values() if r.get("gpu")), "unknown")
    ns_dt = next((r["ns_dtype"] for r in rows.values() if r.get("ns_dtype")), "unknown")
    res = dict(
        settings=dict(
            gpu=gpu_name,
            data="random token ids, fixed seed",
            activation_checkpointing="every decoder layer",
            loss=f"chunked cross-entropy, {CE_CHUNK} tokens per chunk under checkpointing, tied head",
            compute_dtype="bf16 (setup b: fp32 weights under bf16 autocast)",
            newton_schulz_dtype=ns_dt,
            peak="torch.cuda.max_memory_allocated over a training step, max over steps 2..n",
            steady_state="torch.cuda.memory_allocated before a step: weights + optimizer state, no gradients",
            timing="mean over steps 2..n (step 1 excluded for warmup/JIT)",
            muon_lr=MUON_LR,
            rest_lr=REST_LR,
        ),
        rows=rows,
    )
    if g("a", "peak_GiB") and g("d_fused", "peak_GiB"):
        res["ratio_d_fused_to_a_peak"] = g("d_fused", "peak_GiB") / g("a", "peak_GiB")
        res["ratio_d_fused_to_a_step"] = g("d_fused", "step_seconds") / g("a", "step_seconds")
    if g("d", "step_seconds") and g("d_fused", "step_seconds"):
        res["speedup_d_fused_vs_d"] = g("d", "step_seconds") / g("d_fused", "step_seconds")
    if g("b", "step_seconds") and g("d_fused", "step_seconds"):
        res["ratio_d_fused_to_b_step"] = g("d_fused", "step_seconds") / g("b", "step_seconds")
    if g("c_fused", "peak_GiB") and g("d_fused", "peak_GiB"):
        res["ratio_d_fused_to_c_fused_peak"] = g("d_fused", "peak_GiB") / g("c_fused", "peak_GiB")
        res["ratio_d_fused_to_c_fused_step"] = g("d_fused", "step_seconds") / g("c_fused", "step_seconds")
    if g("c_lw_fused", "peak_GiB") and g("d_fused", "peak_GiB"):
        res["ratio_d_fused_to_c_lw_fused_peak"] = g("d_fused", "peak_GiB") / g("c_lw_fused", "peak_GiB")
        res["ratio_d_fused_to_c_lw_fused_step"] = g("d_fused", "step_seconds") / g("c_lw_fused", "step_seconds")
    if g("d", "losses") and g("d_fused", "losses"):
        res["max_loss_diff_d_vs_d_fused"] = max(abs(x - y) for x, y in zip(g("d", "losses"), g("d_fused", "losses")))
    if g("c", "losses") and g("c_fused", "losses"):
        res["max_loss_diff_c_vs_c_fused"] = max(abs(x - y) for x, y in zip(g("c", "losses"), g("c_fused", "losses")))
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    for k, row in rows.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items() if a not in ("env", "step_seconds_list")})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ("rows", "settings")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", choices=SETUPS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize", metavar="RAW_JSONL")
    ap.add_argument("--summary-out", default=os.path.join(HERE, "runs", "paper", "P6_fused", "t4_summary.json"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--model-2b", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--setups", default="a,b,c,c_fused,c_lw,c_lw_fused,d,d_fused,d_frozen,d_frozen_fused")
    ap.add_argument("--setups-2b", default="d,d_fused")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "paper", "P6_fused", "t4_raw.jsonl"))
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, args.summary_out)
    elif args.smoke:
        torch.set_num_threads(2)
        smoke()
    elif args.all:
        run_all(args)
    else:
        child(args)


if __name__ == "__main__":
    main()
