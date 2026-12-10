"""Stage 2, Wave 3 after the smoke test W3s (STAGE2_PLAN.md, W3s2): s3d_rl.py with two changes.
  --offload (copy4 only)  the fp32 master copy and the fp32 momentum live in the machine's main memory (pinned), not
          on the GPU. In each optimizer step a matrix's master and momentum are copied to the GPU, updated there by
          the same operations in the same order, and copied back. Same numbers bit for bit; only where they are kept
          changes. Why: in W3s, copy4 on one 96 GB card ran out of memory in step 2 (the first step that holds
          momentum) at every setting tried. Header: offload, state_bytes_on_gpu.
  Question order on resume: s3d drew the shuffled order of the training questions after restoring the saved random
          state, so a resumed run trained on a different order (the CPU check found it: resume_exact false for all
          three arms). s3e draws the order before the saved state is loaded; a run that is never stopped is unchanged.
  Outputs: s3e_<...>.json[l], study "W3". Everything else is s3d_rl.py's, unchanged.
The rest of this docstring is s3d_rl.py's.
Stage 2, Wave 3 (STAGE2_PLAN.md, Wave 3): s3c_rl.py made resumable for the 9 long runs on rented GPUs. A copy of
s3c_rl.py; the changes are:
  --state-dir D --ckpt-every N  every N steps (and after the last step) the full training state is written to
          D/state.pt (written to a temporary file, then renamed, so a crash while writing keeps the previous one):
          the packed codes, FP8 block scales and g of every decoder matrix, the optimizer's state (ticker: carry and
          8-bit momentum; copy4: fp32 master and momentum; float: the fp32 weights, Muon momentum), the other weights
          and their AdamW state, the random-number states (rounding, data, torch), the step reached, and every row and
          exam logged so far. If D/state.pt exists at start, the run resumes from it: the trainer's state is restored,
          vLLM's weights are refreshed from it, the start exam is not repeated, the log is appended to, and a row
          kind="resume" records the step. vLLM's own sampling state is not saved, so a resumed run draws different
          answers from the step it resumed at than an uninterrupted run would (the same distribution; on the CPU with
          --gen hf, where torch draws the answers, it is bit for bit the uninterrupted run: runs/s3/W3/check).
  Bad steps: if a step's loss or gradient norm is not a finite number, the optimizer step is skipped (the weights stay
          those of the step before), the row is logged with nonfinite=true, training stops, and the final exam is taken
          on those weights (summary: stopped_nonfinite). s3c applied the step first and stopped after it.
  --nan-at K (checks only) makes step K's loss NaN.
  --crash-after K  (checks only) the process exits with code 17 right after step K's state is written, as a crash.
  Outputs: s3d_<...>.json[l], study "W3". Everything else is s3c_rl.py's, unchanged.
The rest of this docstring is s3c_rl.py's.
Stage 2, W3u (STAGE2_PLAN.md): s3b_rl.py made faster, with drafted generation and memory runs. A copy of s3b_rl.py;
the changes are:
  Weight cache (packed arms, on unless --no-weight-cache): before a step's training, every decoder matrix is rebuilt
          once from its codes and cast to the autocast type (bf16); forward, recomputed forward and every micro-batch
          use that copy, and it is dropped before the optimizer step. s3b rebuilt each matrix in fp32 at every use and
          autocast cast it to bf16 the same way, so the numbers are the same bits (checked on the CPU, runs/s3/W3u).
          The weight gradient then arrives in bf16 and is turned into fp32 before it is added (as autocast's cast did).
  --bucket N (default 256; 0 = s3b's batching): a micro-batch's length is rounded up to a multiple of N and it is
          filled up to micro_tokens // length rows with empty rows (padding only, no completion tokens), so training
          sees a small fixed set of shapes. Before step 1 one forward and backward per shape is run with a zero loss
          (warm-up), so the linear-attention library (fla) tunes its kernels for each shape once, not during the steps
          (W3t's profile: 2.3 s of integer fills, Triton's cache clearing between tuning trials, plus the tuning runs).
          Padding changes no completion token's value except through floating-point rounding of other kernel shapes.
  --spec-mtp K (0 = off): vLLM drafts K tokens ahead with the model's own multi-token-prediction layer (bf16, not
          trained) and checks them with the 4-bit model in one pass; accepted tokens come from the 4-bit model's own
          distribution (rejection sampling). Draft acceptance is logged per step (spec_accept_len, spec_accept_rate).
  Out of memory: the run writes <stem>_oom.json (stage, memory) and exits 3, for the memory runs of the other arms.
  Logged in addition: warmup_s, micro_batches, pad_tokens per step; weight_cache_s inside train_s.
  Outputs: s3c_<...>.json[l], study "W3u". Everything else is s3b_rl.py's, unchanged.

The rest of this docstring is s3b_rl.py's.

Stage 2, W3t (STAGE2_PLAN.md): s3_rl.py with real 4-bit generation and the fused matrices sharing one scale. A copy of
s3_rl.py; the changes are:
  Fused groups: the decoder matrices vLLM fuses into one (q/k/v, gate/up, in_proj_qkv/z, in_proj_b/a of a layer) share
          one fp32 matrix scale g, the largest of the group's block scales (absmax / 6) mapped to 448. At the start and
          at every optimizer step, the group's targets are all formed first, g is taken over all of them, then each is
          rounded with it (quant_f8_parts_g). A matrix alone in its group gets exactly s3_rl.py's scale. The same for
          copy4 (its master is rounded on the shared g). Checked at the end: every group has one g (fused_g_equal).
  --gen vllm4  (packed 4-bit arms): vLLM in this process runs the trainer's 4-bit weights with its W4A16 NVFP4 kernel
          (Marlin on Blackwell, W3k). At start a ModelOpt NVFP4 checkpoint is written from the original weights rounded
          as the trainer's start; after the trainer's setup and after every optimizer step the trainer's packed codes,
          FP8 block scales and g (turned into ModelOpt's byte layout) and its other weights (bf16) are written into
          vLLM in place with model_runner.reload_weights (the kernel's own copy is re-made; CUDA graphs stay valid).
          Before step 1 the generator's log-probabilities of 4 fixed MATH texts are compared with the trainer's
          (start_gen_check); a mean gap above 0.1 stops the run (exit 5).
  --profile-step K: at step K the GPU profiler records the training (forward and backward), the optimizer step and
          refresh, and a short decode (256 answers x 64 tokens after a prompt plus 448 tokens of an answer of this
          step, so the context is typical); kernel time is sorted into matmul, attention, linear attention, sampling and
          output, and the rest (<stem>_profile.json, and the top kernels as text).
  Logged per step in addition: train_tokens (prompt + answer tokens of the trained sequences), refresh_s.
  Outputs: s3b_<...>.json[l], study "W3t". Everything else is s3_rl.py's, unchanged.

The rest of this docstring is s3_rl.py's.

Stage 2, Wave 3: s2h_rl.py with the 4-bit arms stored as they are counted (packed), so peak memory can be measured.
A copy of s2h_rl.py; the changes are:
  --storage packed (default for the 4-bit arms; final format only): each decoder matrix is a PackedLinear module, not
          an fp32 Parameter. It keeps the 4-bit codes packed two per byte, the FP8 E4M3 block scales (one byte per 16
          weights) and the one fp32 scale per matrix. The ticker keeps its carry as int8 and its Muon momentum as int8
          codes with one fp32 scale per 128 weights of a row (the values store_int8 stood for). copy4 keeps its fp32
          master copy and fp32 momentum, as before. Forward and backward rebuild one matrix at a time, in fp32, from
          its codes (exactly the fp32 values s2h_rl.py held), and autocast casts it to bf16 as before; nothing of it is
          kept after the layer. The weight gradient is summed over micro-batches into one fp32 buffer per matrix, as
          the fp32 Parameter's .grad was. Every number is computed by the same operations in the same order as
          s2h_rl.py, so on the CPU the weights, codes, carry and momentum are bit for bit equal (runs/s3/check).
          --storage fp32: s2h_rl.py's storage (4-bit values held in fp32 tensors), for that check.
  The matrices are read from the checkpoint on the CPU and packed one at a time on the GPU, so the full fp32 model is
  never on the GPU for the packed arms. Peak memory is reset after setup and logged twice: setup_peak_mem_gb and the
  training peak (mem_gb per step, peak_mem_gb). state_bytes_held: bytes of weights and optimizer state actually held
  per decoder-matrix weight, measured from the tensors (gradient buffer counted separately, grad_bytes_held).
  The vLLM weight copy is streamed one tensor at a time instead of a list of every bf16 weight.
  --task math: train on MATH's training set (7,500 problems), score on MATH-500; the prompt asks for the answer in
          \\boxed{}, and the reward is 1 if the last boxed answer equals the reference after the MATH paper's
          normalization (or equals it as a number). --task gsm8k (default) is unchanged. --hash-log: per-step hashes.
  state_bytes_held_end: the same count after training, once the momentum exists.
  Arms float, ticker and copy4 only (no lora4, no --scales fp32). Outputs: runs/s3/<tag folder via --out>/s3_<...>,
  study "W3".

The rest of this docstring is s2h_rl.py's.

Wave 2d of STAGE2_PLAN.md: s2g_rl.py again, with the ticker's trimmed carry allowed its full range. A copy of
s2g_rl.py; the changes are:
  --leftover trim, ticker: each leftover is capped at half a gap (carry k up to +-L, as P5's round-to-nearest start)
                 instead of (L-1)/2L. With the cap one carry step below half a gap, an RL step (about 1/1000 of a
                 gap) could not reach a rounding boundary at step 1, and Wave 2c's (c2c) changed almost no values at
                 first. A carry of exactly +-L is a tie; ties are counted at the start (start_carry_ties). copy4
                 keeps 0.4999 of a gap; both keep no leftover on each block's largest value.
  --tripwire5 X  stop with exit 4 (and no final exam) if the share of 4-bit values changed at step 5 is below X.
  Outputs: runs/s2/W2d/s2h_<...>.json[l], study "W2d". Everything else is s2g_rl.py's, unchanged.

The rest of this docstring is s2g_rl.py's.

Wave 2c of STAGE2_PLAN.md: s2_rl.py with a GPTQ start that keeps the start's information. A copy of s2_rl.py; the
changes are:
  --start gptq --start-file F   F is written by s2g_gptq_qwen.py --save-start: {"q": the GPTQ 4-bit values (final
                 format, projected onto its own rule), "corrected": GPTQ's corrected values, the values it rounded}.
                 The 4-bit weights at step 0 are the GPTQ values, unchanged. Ticker: carry = corrected - 4-bit value,
                 in gaps on its own side, 8-bit, rounded at random (carry_code_v, as P5's round-to-nearest start);
                 leftovers beyond half a gap are clamped and counted (start_carry_violations). copy4: the fp32
                 master copy starts at the corrected values. (s2_rl.py: carry 0, master = the 4-bit values.)
  Logged at the start in addition: start_requant_codes_changed, the codes the format's own rule would change if it
  re-rounded the finer state with a step of 0 (ticker: 4-bit value + carry; copy4: the master), as a share.
  Outputs: runs/s2/W2c/s2g_<...>.json[l], study "W2c". Everything else is s2_rl.py's, unchanged.

The rest of this docstring is s2_rl.py's.

Wave 2 of STAGE2_PLAN.md: P5's RL (GRPO on GSM8K, Qwen3.5-0.8B) again, in the paper's final 4-bit format and from
a GPTQ start. A copy of p5_rl.py; the changes are:
  --scales fp8   (default) every 4-bit model uses the final format of W1c (s2_gpt2.py's block_scale_f8, as NVFP4):
                 E2M1 values times an FP8 E4M3 scale per block of 16, under one fp32 scale per matrix that maps the
                 matrix's largest block scale (absmax / 6) to 448; scales rounded to nearest E4M3, never below 2^-9;
                 values above 6 clip to 6. The block scales are stored state, recomputed from the target every step
                 (as s2_gpt2.ticker_update_v2 with today's carry, k/(2L) of the gap). Covers the ticker and copy4.
  --scales fp32  p5_rl.py's format and code paths, unchanged (absmax / 6 in fp32); with --start rtn it repeats
                 p5_rl.py bit for bit (the Wave 2 check).
  --start gptq --start-file F   the 4-bit arms start from the decoder matrices in F (written by s2_gptq_qwen.py
                 --save-start, already in the final format). Ticker: carry 0. copy4: the fp32 master copy starts at
                 those values, so both arms start from the same model. --start rtn: as P5 (round the bf16 weights to
                 nearest; ticker carry = the leftover; copy4 master = the bf16 weights).
  --save         (as p5_rl.py) writes the trained parameters to <stem>.pt; used by the 16-bit arm (a2), whose final
                 weights s2_gptq_qwen.py --weights rounds afterwards.
  Logged in addition: carry-range violations (must be 0) and FP8 block scales at the 2^-9 floor, per step.
Outputs go to runs/s2/W2/s2_<arm>_<opt>[_c<bits>]_<scales>_<start>_<gen>_s<seed><tag>.json[l].

The rest of this docstring is p5_rl.py's.

P5 of PAPER_PLAN.md: full-parameter RL (GRPO on GSM8K) with 4-bit weights and no float copy, on the Qwen3.5 small
series (hybrid Gated DeltaNet : gated attention at 3 : 1; text only).

Arms (--arm):
  float   full-parameter RL with an fp32 copy of every weight, bf16 autocast (the usual way; arm (a))
  lora4   every 2D linear weight inside the decoder layers frozen at 4-bit round-to-nearest, LoRA rank 32 trained on
          them (QeRL-style; arm (b)); everything else frozen too; always AdamW
  copy4   full-parameter on 4-bit weights with an fp32 master copy, as DeepSeek-V4's FP4 quantization-aware
          post-training (arm (d)): the optimizer updates the fp32 copy with the gradient taken at the 4-bit weights
          (straight-through), and the 4-bit weights used for training and generation are the copy rounded to nearest
          after every step (block scales recomputed); fp32 optimizer state
  ticker  full-parameter on 4-bit weights with no float copy (ours; arm (c)): each step
            target = stored 4-bit weight + carry - lr * update
            new weight = nearest 4-bit value of the target (block scales recomputed from the target)
            new carry  = target - new weight, an integer k in -L..L standing for k/(2L) of the gap on its own side,
                         rounded at random, L = 2^(b-1) - 1 (b = --carry-bits; b=8: k/254)
The 4-bit format is side_gpt2.py's: E2M1 values {0,.5,1,1.5,2,3,4,6} with sign, times an fp32 scale per block of 16
along the input dimension (absmax / 6). The 4-bit / ticker treatment covers every 2D linear weight inside the decoder
layers (attention q/k/v/o, Gated DeltaNet in_proj_qkv/z/a/b and out_proj, MLP gate/up/down). The embedding (tied to the
output head), norms, conv1d, A_log, dt_bias use float AdamW at --lr.

Optimizer (--opt) for the decoder matrices:
  muon   Nesterov 0.95, 5 Newton-Schulz steps (3.4445, -4.7750, 2.0315), update scaled by max(1, rows/cols)**0.5;
         float arm: fp32 momentum; ticker: 8-bit momentum (random rounding, fp32 scale per 128 weights)
  adamw  float arm: AdamW with fp32 moments; ticker: AdamW direction m^/(sqrt(v^)+eps) with 8-bit moments
         (m: 8-bit integers, random rounding, fp32 scale per 128 weights; sqrt(v): FP8 E4M3, round to nearest, fp32
         scale per 128 weights, because a linear 8-bit grid flushes small second moments to zero)
  The ticker carries whichever update is used.

GRPO: --answers answers (8) to each of --questions questions (64) of the GSM8K train set per step, sampled at
temperature 1; reward 1 if the final number matches the '####' answer; advantage = (reward - group mean) / (group std
+ 1e-4); one on-policy update per step (so the clipped ratio is 1 and the loss is the policy gradient), token-mean over
the step, no KL term. Prompt: the model's chat template in non-thinking mode with one fixed instruction.

Generation (--gen): hf = the trainer model's own generate with KV cache; vllm = vLLM in the same process, with the
trained weights copied in (bf16) after every optimizer step. With vllm the gap between the probabilities the generator
and the trainer give each sampled token is logged.

Eval: GSM8K test (1,319 questions), greedy, at step 0 and at the end (and every --eval-every steps); per-question
correctness is saved so paired confidence intervals can be computed later.

Environment (tested on Colab A100-40GB and T4, 2026-10-28): pip install vllm==0.32.0 transformers==5.19.0
flash-linear-attention pyarrow (vLLM 0.32 wants transformers < 5.20; Qwen3.5 needs >= 5.2). If the conv1d of the Gated
DeltaNet fails with CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH, two cuDNN wheels share one folder: pip uninstall
nvidia-cudnn-cu12, then pip install --force-reinstall --no-deps nvidia-cudnn-cu13==<the version torch wants>.
causal-conv1d is not needed (torch's conv1d is used). On a T4 (no bf16) everything runs in fp16 with loss scaling, but
the full-parameter arms of the 0.8B model do not fit in its 15 GB; the pilot settings are in runs/paper/P5_PILOT.md.

Run:  python p5_rl.py --arm ticker --opt adamw --gen vllm --questions 32
      python p5_rl.py --arm float --steps 0 --gen vllm   (just the float GSM8K test accuracy)
Writes runs/paper/p5_<arm>_<opt>[_c<bits>]_<gen>_s<seed><tag>.jsonl (one line per step) and .json (summary).
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import sys
import time
import types
import urllib.request

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch touches the GPU
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # vLLM in this process, so weights can be copied in
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
GSM_URL = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/{}-00000-of-00001.parquet"
INSTRUCTION = "Solve the problem step by step. At the end, write the final answer as a single number after '####'."
MATH_TRAIN_URL = "https://huggingface.co/api/datasets/DigitalLearningGmbH/MATH-lighteval/parquet/default/train/0.parquet"
MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
TASK = "gsm8k"  # set from --task in main(); "math" switches the prompt and the answer check


# ---------------------------------------------------------------- data and reward

def fetch(url, name):
    path = os.path.join(HERE, "data", name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def load_gsm8k(split):
    import pyarrow.parquet as pq
    rows = pq.read_table(fetch(GSM_URL.format(split), f"gsm8k_{split}.parquet")).to_pylist()
    return [dict(q=r["question"], gold=parse_number(r["answer"].split("####")[-1])) for r in rows]


NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def parse_number(s):
    nums = NUM.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").replace("$", ""))
    except ValueError:
        return None


def extract_answer(text):
    """The final number: inside the last \\boxed{}, else after the last '####', else the last number in the text."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        return parse_number(boxed[-1])
    if "####" in text:
        v = parse_number(text.rsplit("####", 1)[-1])
        if v is not None:
            return v
    return parse_number(text)


def reward(text, gold):
    if TASK == "math":
        return math_reward(text, gold)
    a = extract_answer(text)
    return float(a is not None and gold is not None and abs(a - gold) <= 1e-6 * max(1.0, abs(gold)))


# ---------------------------------------------------------------- MATH (competition maths) and MATH-500

def last_boxed(text):
    """The contents of the last \\boxed{...} (or \\fbox{...}), braces matched; None if there is none."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def _fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        out += "\\frac"
        if p[:1] == "{" or len(p) < 2:
            out += p
        else:  # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}
            a, b, rest = p[0], p[1], p[2:]
            out += "{" + a + "}" + (("{" + b + "}" + rest) if b != "{" else (b + rest))
    return out


def normalize_math(s):
    """The answer normalization of the MATH paper's checker (Hendrycks et al. 2021, strip_string), lightly extended."""
    if s is None:
        return None
    s = s.strip().replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:  # "x = 5" -> "5"
        s = s.split("=")[1]
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = "\\frac{" + m.group(1) + "}{" + m.group(2) + "}"
    s = re.sub(r"(\d),(\d\d\d)", r"\1\2", s)  # 1,000 -> 1000
    s = s.rstrip(".")
    return s


def math_reward(text, gold):
    """1 if the last boxed answer equals the gold answer after normalization (or as numbers), else 0."""
    a = normalize_math(last_boxed(text))
    if a is None or gold is None:
        return 0.0
    if a == gold:
        return 1.0
    try:
        x, y = float(a), float(gold)
        return float(abs(x - y) <= 1e-6 * max(1.0, abs(y)))
    except ValueError:
        return 0.0


def load_math(split):
    """train: the MATH training set (7,500 problems); test: MATH-500 (500 of MATH's test problems, none in train)."""
    if split == "train":
        import pyarrow.parquet as pq
        rows = pq.read_table(fetch(MATH_TRAIN_URL, "math_train.parquet")).to_pylist()
        return [dict(q=r["problem"], gold=normalize_math(last_boxed(r["solution"]))) for r in rows
                if last_boxed(r["solution"]) is not None]
    rows = [json.loads(l) for l in open(fetch(MATH500_URL, "math500_test.jsonl")) if l.strip()]
    return [dict(q=r["problem"], gold=normalize_math(r["answer"])) for r in rows]


def build_prompt(tok, question):
    msgs = [{"role": "user", "content": f"{question}\n\n{MATH_INSTRUCTION if TASK == 'math' else INSTRUCTION}"}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- 4-bit grid (side_gpt2.py)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
BLOCK = 16
MBLOCK = 128
GRID = torch.cat([-E2M1.flip(0)[:-1], E2M1])  # the 15 signed 4-bit values, -6..6
GRID_MID = (GRID[1:] + GRID[:-1]) / 2
GAP_UP = torch.cat([GRID[1:] - GRID[:-1], torch.tensor([2.0])])  # gap to the next value up (2 above +6)
GAP_DN = torch.cat([torch.tensor([2.0]), GRID[1:] - GRID[:-1]])  # gap to the next value down (2 below -6)


def block_scale(w):
    """One fp32 scale per block of 16 weights along the input dimension: absmax / 6. Shape (out, in / 16, 1)."""
    return w.view(w.size(0), -1, BLOCK).abs().amax(-1, keepdim=True).clamp_min(1e-12) / 6


def quantize_rtn(w):
    """Round w (out, in) to nearest on the scaled E2M1 grid."""
    grid = E2M1.to(w.device)
    wb, s = w.view(w.size(0), -1, BLOCK), block_scale(w)
    x = wb / s
    idx = torch.bucketize(x.abs(), (grid[1:] + grid[:-1]) / 2)
    return (grid[idx] * x.sign() * s).view_as(w)


def on_grid(w):
    v = (w.view(w.size(0), -1, BLOCK) / block_scale(w)).abs()
    return bool(((v.unsqueeze(-1) - E2M1.to(w.device)).abs().amin(-1) < 1e-4).all())


def side_gaps(x):
    """For codes x already on the signed grid: the gaps to the next value up and down."""
    i = torch.bucketize(x, GRID_MID.to(x.device))
    return GAP_UP.to(x.device)[i], GAP_DN.to(x.device)[i]


def carry_code(r, x_new, L, gen):
    """The leftover r (in code units of the new block scale) as integers -L..L standing for k/(2L) of the gap on its
    own side, rounded at random."""
    up, dn = side_gaps(x_new)
    c = 2 * L * r / torch.where(r > 0, up, dn)
    lo = c.floor()
    k = (lo + (torch.rand(c.shape, generator=gen, device=c.device) < c - lo)).clamp(-L, L)
    return k.to(torch.int8 if L <= 127 else torch.int16)


# ---------------------------------------------------------------- the final format: FP8 (E4M3) block scales (W1c)

FP8_MAX = 448.0


def block_scale_f8(w):
    """FP8 block scales for a matrix w (out, in), as s2_gpt2.block_scale_f8 with the whole matrix as one 'layer':
    absmax / 6 per block of 16, divided by one fp32 scale g per matrix that maps the largest block scale to 448,
    rounded to the nearest E4M3 value, never below 2^-9, times g. Returns (scales (out, in / 16, 1) as fp32 values,
    number of blocks floored at 2^-9 as a 0-dim tensor)."""
    exact = block_scale(w)
    g = exact.amax() / FP8_MAX
    ratio = exact / g
    return ratio.clamp_min(2.0 ** -9).to(torch.float8_e4m3fn).float() * g, (ratio < 2.0 ** -9).sum()


def rtn_codes(x):
    """x in scale units -> the nearest signed E2M1 value (beyond 6 clips to 6)."""
    grid = E2M1.to(x.device)
    return grid[torch.bucketize(x.abs(), (grid[1:] + grid[:-1]) / 2)] * x.sign()


def quant_f8(w):
    """w (out, in) in the final format: (codes (out, in / 16, 16), scales (out, in / 16, 1), floored blocks)."""
    s, fl = block_scale_f8(w)
    return rtn_codes(w.view(w.size(0), -1, BLOCK) / s), s, fl


def quantize_rtn_f8(w):
    x, s, _ = quant_f8(w)
    return (x * s).view_as(w)


def on_grid_s(w, s):
    """w (out, in) is a signed E2M1 value times its stored block scale s, in every entry."""
    v = (w.view(w.size(0), -1, BLOCK) / s).abs()
    return bool(((v.unsqueeze(-1) - E2M1.to(w.device)).abs().amin(-1) < 1e-4).all())


TRIM_COPY4 = 0.4999  # --leftover trim: copy4's largest leftover kept, as a share of the gap (the ticker keeps (L-1)/2L)


def carry_code_v(r, x_new, L, gen):
    """carry_code with the count of leftovers beyond the carry's range before clamping (must be 0)."""
    up, dn = side_gaps(x_new)
    c = 2 * L * r / torch.where(r > 0, up, dn)
    viol = (c.abs() > L * (1 + 1e-5) + 1e-4).sum()
    lo = c.floor()
    k = (lo + (torch.rand(c.shape, generator=gen, device=c.device) < c - lo)).clamp(-L, L)
    return k.to(torch.int8 if L <= 127 else torch.int16), viol


def store_int8(a, gen):
    """a (out, in) rounded at random to 8-bit integers (-127..127) times one fp32 scale per 128 weights of a row;
    returned as the float values the integers stand for."""
    ab = a.view(a.size(0), -1, math.gcd(a.size(1), MBLOCK))
    s = ab.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    x = ab / s
    lo = x.floor()
    q = lo + (torch.rand(x.shape, generator=gen, device=a.device) < x - lo)
    return (q * s).view_as(a)


def store_fp8(a):
    """a (out, in), not negative, stored as FP8 E4M3 (round to nearest) times one fp32 scale per 128 weights of a row
    (absmax / 448); returned as the float values the codes stand for."""
    ab = a.view(a.size(0), -1, math.gcd(a.size(1), MBLOCK))
    s = ab.amax(-1, keepdim=True).clamp_min(1e-30) / 448
    return ((ab / s).to(torch.float8_e4m3fn).float() * s).view_as(a)


def newton_schulz(G, steps=5):
    """Approximately orthogonalise G (push its singular values towards 1), as in Keller Jordan's Muon."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


# ---------------------------------------------------------------- packed storage (s3)

def block_scale_f8_parts(w):
    """block_scale_f8 split into what is stored: (E4M3 ratios (out, in / 16, 1), the fp32 scale g, floored blocks).
    The scales are ratio.float() * g, the same operations as block_scale_f8."""
    exact = block_scale(w)
    g = exact.amax() / FP8_MAX
    ratio = exact / g
    return ratio.clamp_min(2.0 ** -9).to(torch.float8_e4m3fn), g, (ratio < 2.0 ** -9).sum()


def quant_f8_parts(w):
    """quant_f8 returning the stored parts: (codes (out, in / 16, 16) as fp32 values, E4M3 ratios, g, floored)."""
    r8, g, fl = block_scale_f8_parts(w)
    s = r8.float() * g
    return rtn_codes(w.view(w.size(0), -1, BLOCK) / s), r8, g, fl


def group_g(ws):
    """The one fp32 matrix scale of a fused group: its largest block scale (absmax / 6) mapped to 448 (s3b)."""
    return torch.stack([block_scale(w).amax() for w in ws]).amax() / FP8_MAX


def quant_f8_parts_g(w, g):
    """quant_f8_parts with a given matrix scale g (the group's); with g = this matrix's own it is quant_f8_parts."""
    exact = block_scale(w)
    ratio = exact / g
    r8 = ratio.clamp_min(2.0 ** -9).to(torch.float8_e4m3fn)
    s = r8.float() * g
    return rtn_codes(w.view(w.size(0), -1, BLOCK) / s), r8, g, (ratio < 2.0 ** -9).sum()


FUSED = [("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("in_proj_qkv", "in_proj_z"), ("in_proj_b", "in_proj_a")]


def fused_groups(names):
    """Decoder matrix names (in order) -> groups that vLLM fuses into one matrix (one g each), in order of first member."""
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


def _nibble_lut():
    """GRID index (pack_codes: 0..14 for -6..6) -> ModelOpt's 4 bits (sign << 3 | magnitude index), for whole bytes."""
    lut = torch.zeros(16, dtype=torch.uint8)
    for i in range(15):
        lut[i] = (8 | (7 - i)) if i < 7 else (i - 7)
    b = torch.arange(256)
    return (lut[b & 15] | (lut[b >> 4] << 4)).to(torch.uint8)


BYTE_LUT = _nibble_lut()
E2M1_SIGNED = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
NVFP4_IGNORE = ["lm_head", "model.visual*", "mtp*"]  # kept in 16 bits, as the trainer keeps them


def to_modelopt(codes, r8, g, shape):
    """Packed codes -> ModelOpt NVFP4 (weight uint8 (out, in/2), even column in the low 4 bits; weight_scale FP8 (out,
    in/16); weight_scale_2 = g, 0-dim fp32). The kernel's value is the same x * r8 * g."""
    lut = BYTE_LUT.to(codes.device)
    return (lut[codes.long()].view(shape[0], shape[1] // 2), r8.reshape(shape[0], shape[1] // BLOCK),
            g.reshape(()).float())


def modelopt_dense(w, ws, g):
    """A ModelOpt NVFP4 matrix read back to fp32 values (checks to_modelopt)."""
    t = E2M1_SIGNED.to(w.device)
    v = torch.stack([t[(w & 15).long()], t[(w >> 4).long()]], -1).reshape(w.size(0), -1)
    return (v.view(w.size(0), -1, BLOCK) * (ws.float() * g).unsqueeze(-1)).view(w.size(0), -1)


def pack_codes(x):
    """Signed E2M1 values (any shape, even count) -> uint8, two 4-bit indices into GRID per byte."""
    i = torch.bucketize(x.reshape(-1), GRID_MID.to(x.device)).to(torch.uint8)
    return i[0::2] | (i[1::2] << 4)


def unpack_codes(b, shape):
    i = torch.stack([b & 15, b >> 4], -1).reshape(-1).long()
    return GRID.to(b.device)[i].view(shape)


def store_int8_parts(a, gen):
    """store_int8 returning what is stored: (int8 codes (out, in / m, m), fp32 scales (out, in / m, 1)); the values are
    codes.float() * scales, the same numbers store_int8 returned (same random draws, same order)."""
    ab = a.view(a.size(0), -1, math.gcd(a.size(1), MBLOCK))
    s = ab.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    x = ab / s
    lo = x.floor()
    q = lo + (torch.rand(x.shape, generator=gen, device=a.device) < x - lo)
    return q.to(torch.int8), s


class _Rebuild(torch.autograd.Function):
    """Returns the matrix rebuilt from its codes (fp32, the values s2h_rl.py held). Its gradient is added to the
    module's fp32 buffer .grad, as autograd adds a Parameter's gradient to .grad."""

    @staticmethod
    def forward(ctx, anchor, mod):
        ctx.mod = mod
        return mod.dense() if mod.cache is None else mod.cache  # s3c: the step's bf16 copy (same bits as the cast)

    @staticmethod
    def backward(ctx, g):
        mod = ctx.mod
        g = g.to(torch.float32)  # s3c: a bf16 gradient from the cached copy; exactly what autocast's cast-back gave
        if mod.grad is None:
            mod.grad = g
        else:
            mod.grad += g
        return None, None


class PackedLinear(nn.Module):
    """A decoder matrix stored packed: 4-bit codes, FP8 block scales and the fp32 matrix scale."""

    def __init__(self, out_f, in_f, bias, device):
        super().__init__()
        self.shape = (out_f, in_f)
        self.bias = bias
        self.codes = torch.empty(out_f * in_f // 2, dtype=torch.uint8, device=device)
        self.r8 = torch.empty(out_f, in_f // BLOCK, 1, dtype=torch.float8_e4m3fn, device=device)
        self.g = torch.empty((), dtype=torch.float32, device=device)
        self.anchor = torch.zeros((), device=device, requires_grad=True)  # not trained; makes backward run
        self.grad = None
        self.cache = None  # s3c: the step's weight in the autocast type, or None

    def x(self):
        """The codes as signed E2M1 values (out, in / 16, 16)."""
        return unpack_codes(self.codes, (self.shape[0], -1, BLOCK))

    def scale(self):
        return self.r8.float() * self.g

    def dense(self):
        return (self.x() * self.scale()).view(self.shape)

    def numel(self):
        return self.shape[0] * self.shape[1]

    def set(self, x, r8, g):
        self.codes = pack_codes(x)
        self.r8, self.g = r8, g.reshape(())

    def forward(self, inp):
        return F.linear(inp, _Rebuild.apply(self.anchor, self), self.bias)


def nbytes(t):
    return t.numel() * t.element_size()


@torch.no_grad()
def state_hashes(mopt, mats, packed):
    """SHA-256 (first 16 hex digits) over all decoder matrices, in order, of: the weights (fp32 values), the ticker's
    carry (int8), the Muon momentum (fp32 values it stands for) and copy4's master (fp32). Equal hashes = equal bits,
    except that a weight of -0 counts as +0: the packed codes have one zero, and +0 and -0 multiply the same."""
    import hashlib
    hs = {k: hashlib.sha256() for k in ("weights", "carry", "momentum", "master")}
    add = lambda k, t: hs[k].update(t.detach().contiguous().cpu().numpy().tobytes())  # noqa: E731
    for p in mats:
        st = mopt.state[p] if mopt is not None else {}
        add("weights", (p.dense() if packed else p.detach()).float().reshape(-1) + 0.0)  # -0 -> +0 (packed codes keep no sign for 0)
        if "carry" in st:
            add("carry", st["carry"].reshape(-1))
        if "mq" in st:
            add("momentum", (st["mq"].float() * st["ms"]).reshape(-1))
        elif "momentum" in st:
            add("momentum", st["momentum"].reshape(-1))
        if "master" in st:
            add("master", st["master"].reshape(-1))
    return {k: h.hexdigest()[:16] for k, h in hs.items()}


class PackedOpt:
    """MatrixOpt's final-format path (step_f8 with Muon) on PackedLinear modules: the same operations in the same
    order, on the stored parts. ticker: int8 carry, int8 momentum codes with fp32 scales per 128. copy4: fp32 master
    and fp32 momentum. Works with GradScaler (disabled) and clip_grad_norm_ through each module's .grad."""

    def __init__(self, mods, lr, gen, ticker, carry_bits=8, momentum=0.95, weight_decay=0.0):
        assert carry_bits <= 8
        self.mods, self.gen, self.ticker, self.master, self.fp8 = mods, gen, ticker, not ticker, True
        self.offload = False  # s3e: copy4's master and momentum in main memory (set by main())
        self.param_groups = [dict(lr=lr, momentum=momentum, weight_decay=weight_decay)]
        self.L = 2 ** (carry_bits - 1) - 1
        self.state = {m: {} for m in mods}
        self.changed, self.total, self.upd_sq, self.upd_n, self.viol, self.floored = 0, 0, 0.0, 0, 0, 0
        self.start_info = {}
        self.groups = [[m] for m in mods]  # s3b: set to the fused groups by main()

    def home(self, t):
        """s3e: where a copy4 master or momentum tensor is kept: a fresh copy in main memory (pinned when a GPU is
        used, so the copies to and from the GPU are fast) with --offload, else t itself."""
        if not self.offload:
            return t
        h = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=torch.cuda.is_available())
        return h.copy_(t)

    @torch.no_grad()
    def init_storage(self, dense, start=None):
        """MatrixOpt.init_storage_f8, per module, from its fp32 weight dense(m) (read from the checkpoint and moved to
        the device one matrix at a time). The ticker's carry draws its random numbers in the same order. s3b: a fused
        group is rounded on one g taken over all its members (and the requant check re-rounds on the group's g)."""
        changed, total, left_max, fl_sum = 0, 0, 0.0, 0
        sviol, requant, rtotal, trimmed, ties = 0, 0, 0, 0, 0
        for grp in self.groups:
            w0s = {}
            for m in grp:
                w = dense(m)
                if start is not None:
                    w0s[m] = tuple(t.to(w.device, torch.float32) for t in start[m])
                else:
                    w0s[m] = (w, w)
                del w
            gs = group_g([w0s[m][0] for m in grp])
            fines = {}
            for m in grp:
                w0, c0 = w0s.pop(m)
                x, r8, g, fl = quant_f8_parts_g(w0, gs)
                s = r8.float() * g
                fl_sum += int(fl)
                if start is not None and getattr(self, "trim", False):
                    r = c0.view_as(x) / s - x
                    up, dn = side_gaps(x)
                    tz = 0.5 if self.ticker else TRIM_COPY4
                    rt = torch.maximum(torch.minimum(r, tz * up), -tz * dn)
                    rt = torch.where(x.abs() == x.abs().amax(-1, keepdim=True), torch.zeros_like(rt), rt)
                    trimmed += int((rt != r).sum())
                    c0 = ((x + rt) * s).view_as(w0)
                if start is not None:
                    changed += ((x * s).view_as(w0) - w0).view_as(x).abs().gt(1e-5 * s).sum().item()
                    total += w0.numel()
                    left_max = max(left_max, (w0.view_as(x) / s - x).abs().max().item())
                st = self.state[m]
                if self.master:
                    st["master"] = self.home(c0.clone())
                    fine = c0
                else:
                    if start is None:
                        st["carry"] = carry_code((w0.view_as(x) / s - x), x, self.L, self.gen)
                    else:
                        st["carry"], v = carry_code_v((c0.view_as(x) / s - x), x, self.L, self.gen)
                        sviol += int(v)
                        ties += int((st["carry"].abs() == self.L).sum())
                    k = st["carry"].float()
                    up, dn = side_gaps(x)
                    fine = (x * s + k / (2 * self.L) * torch.where(k > 0, up, dn) * s).view(m.shape)
                fines[m] = (fine, x)
                m.set(x, r8, g)
                del w0, c0
            gf = group_g([f for f, _ in fines.values()])
            for m in grp:
                fine, x = fines.pop(m)
                xr, _, _, _ = quant_f8_parts_g(fine, gf)
                requant += int((xr != x).sum())
                rtotal += x.numel()
                del fine
        self.start_info = dict(start_fp8_floored=fl_sum,
                               start_requant_codes_changed=requant / rtotal if rtotal else None)
        if start is not None and self.ticker:
            self.start_info["start_carry_violations"] = sviol
            self.start_info["start_carry_ties"] = ties / rtotal if rtotal else None
        if start is not None and getattr(self, "trim", False):
            self.start_info.update(leftover="trim", start_leftover_trimmed=trimmed / rtotal if rtotal else None)
        if start is not None:
            self.start_info.update(start_values_moved=changed, start_values=total, start_leftover_max=left_max)

    @torch.no_grad()
    def direction(self, m, group):
        st = self.state[m]
        g = m.grad.float()
        beta = group["momentum"]
        if self.ticker:
            buf = (st["mq"].float() * st["ms"]).view(m.shape) if "mq" in st else torch.zeros(m.shape, device=g.device)
        elif self.offload:  # s3e: the same operations on a GPU copy, then copied back
            buf = (st["momentum"].to(g.device, copy=True) if "momentum" in st
                   else torch.zeros(m.shape, device=g.device))
        else:
            buf = st.setdefault("momentum", torch.zeros(m.shape, device=g.device))
        buf.lerp_(g, 1 - beta)
        u = g.lerp(buf, beta)  # Nesterov
        if self.ticker:
            st["mq"], st["ms"] = store_int8_parts(buf, self.gen)
        elif self.offload:
            if "momentum" in st:
                st["momentum"].copy_(buf)
            else:
                st["momentum"] = self.home(buf)
        del buf
        return max(1, m.shape[0] / m.shape[1]) ** 0.5 * newton_schulz(u).to(torch.float32)

    @torch.no_grad()
    def step(self):
        """s3b: per fused group, every member's target first, then one g over all targets, then each is rounded."""
        group = self.param_groups[0]
        lr, wd = group["lr"], group["weight_decay"]
        for grp in self.groups:
            pend = []
            for m in grp:
                if m.grad is None:
                    continue
                delta = -lr * self.direction(m, group)
                st = self.state[m]
                x, s_old = m.x(), m.scale()
                p = (x * s_old).view(m.shape)
                if self.master:  # s3e: with --offload, a GPU copy of the master (copied back below)
                    mg = st["master"].to(delta.device, copy=True) if self.offload else st["master"]
                if wd:
                    delta.add_(mg if self.master else p, alpha=-lr * wd)
                self.upd_sq += delta.square().sum().item()
                self.upd_n += delta.numel()
                if self.master:
                    w_tilde = mg.add_(delta)
                    if self.offload:
                        st["master"].copy_(mg)
                else:
                    k = st["carry"].float()
                    up, dn = side_gaps(x)
                    w_tilde = (p.view_as(x) + delta.view_as(x) + k / (2 * self.L) * torch.where(k > 0, up, dn) * s_old
                               ).view(m.shape)
                pend.append((m, x, w_tilde))
                del delta, p
            if not pend:
                continue
            assert len(pend) == len(grp), "a fused group must be updated together"
            gs = group_g([w for _, _, w in pend])
            for m, x, w_tilde in pend:
                st = self.state[m]
                x_new, r8, g, fl = quant_f8_parts_g(w_tilde, gs)
                if self.ticker:
                    st["carry"], viol = carry_code_v(w_tilde.view_as(x) / (r8.float() * g) - x_new, x_new, self.L,
                                                     self.gen)
                    self.viol += int(viol)
                self.floored += int(fl)
                self.changed += (x_new != x).sum().item()
                self.total += x.numel()
                m.set(x_new, r8, g)
            del pend

    def fused_g_equal(self):
        """Every fused group holds one g (s3b)."""
        return all(all(bool(m.g == grp[0].g) for m in grp) for grp in self.groups)

    def zero_grad(self, set_to_none=True):
        for m in self.mods:
            m.grad = None

    def read_f8(self):
        out = (self.viol, self.floored)
        self.viol, self.floored = 0, 0
        return out

    def read(self):
        out = (self.changed / self.total if self.total else None,
               math.sqrt(self.upd_sq / self.upd_n) if self.upd_n else None)
        self.changed, self.total, self.upd_sq, self.upd_n = 0, 0, 0.0, 0
        return out

    def held_bytes(self, gpu_only=False):
        """Bytes of the matrices' weights and optimizer state actually held, and the weights they cover. s3e:
        gpu_only counts only what is on the GPU (with --offload, copy4's master and momentum are not)."""
        b, n = 0, 0
        for m in self.mods:
            n += m.shape[0] * m.shape[1]
            b += nbytes(m.codes) + nbytes(m.r8) + 4
            b += sum(nbytes(t) for t in self.state[m].values()
                     if torch.is_tensor(t) and not (gpu_only and self.offload and t.device.type == "cpu"))
        return b, n


# ---------------------------------------------------------------- optimizer for the decoder matrices

class MatrixOpt(torch.optim.Optimizer):
    """Muon or AdamW on the decoder matrices, stored in float (fp32 weights and state) or as the ticker (4-bit weights,
    b-bit carry, 8-bit optimizer state)."""

    def __init__(self, params, lr, gen, opt, ticker, carry_bits=8, momentum=0.95, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, master=False, fp8=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, betas=betas, eps=eps, weight_decay=weight_decay))
        self.gen, self.opt, self.ticker, self.master, self.fp8 = gen, opt, ticker, master, fp8
        self.L = 2 ** (carry_bits - 1) - 1
        self.changed, self.total = 0, 0  # 4-bit codes changed, summed over steps since the last read
        self.upd_sq, self.upd_n = 0.0, 0  # squared size of lr * update, for matching Muon's lr to AdamW's
        self.viol, self.floored = 0, 0  # final format only: carry-range violations, FP8 scales at the floor
        self.start_info = {}

    @torch.no_grad()
    def init_storage_f8(self, start=None):
        """The final format (FP8 block scales). start: None (round the pretrained weights to nearest; the ticker's
        carry starts as the leftover, copy4's master as the pretrained weights) or {param: (4-bit values in the final
        format, GPTQ's corrected values)} (the GPTQ start; ticker carry = corrected - 4-bit value, copy4 master =
        corrected; the 4-bit weights are the GPTQ values)."""
        changed, total, left_max, fl_sum = 0, 0, 0.0, 0
        sviol, requant, rtotal, trimmed, ties = 0, 0, 0, 0, 0
        for group in self.param_groups:
            for p in group["params"]:
                if start is not None:
                    w0, c0 = (t.to(p.device, torch.float32) for t in start[p])
                else:
                    w0 = c0 = p.detach().float()
                x, s, fl = quant_f8(w0)
                fl_sum += int(fl)
                if start is not None and getattr(self, "trim", False):  # --leftover trim: keep GPTQ's leftover only as
                    r = c0.view_as(x) / s - x  # far as the format can hold it without the block scales changing
                    up, dn = side_gaps(x)  # just under half a gap: an exact tie can round either way in fp32
                    tz = 0.5 if self.ticker else TRIM_COPY4  # ticker: the carry's full range, k up to +-L (Wave 2d)
                    rt = torch.maximum(torch.minimum(r, tz * up), -tz * dn)
                    rt = torch.where(x.abs() == x.abs().amax(-1, keepdim=True), torch.zeros_like(rt), rt)
                    trimmed += int((rt != r).sum())
                    c0 = ((x + rt) * s).view_as(w0)
                if start is not None:  # the start file is already in the final format: a fixed point of quant_f8
                    changed += ((x * s).view_as(w0) - w0).view_as(x).abs().gt(1e-5 * s).sum().item()
                    total += w0.numel()
                    left_max = max(left_max, (w0.view_as(x) / s - x).abs().max().item())
                if self.master:
                    self.state[p]["master"] = c0.clone()
                    fine = c0
                elif self.ticker:
                    if start is None:
                        self.state[p]["carry"] = carry_code((w0.view_as(x) / s - x), x, self.L, self.gen)
                    else:
                        self.state[p]["carry"], v = carry_code_v((c0.view_as(x) / s - x), x, self.L, self.gen)
                        sviol += int(v)
                        ties += int((self.state[p]["carry"].abs() == self.L).sum())
                    k = self.state[p]["carry"].float()
                    up, dn = side_gaps(x)
                    fine = (x * s + k / (2 * self.L) * torch.where(k > 0, up, dn) * s).view_as(p)
                if self.master or self.ticker:
                    xr, _, _ = quant_f8(fine)
                    requant += int((xr != x).sum())
                    rtotal += x.numel()
                self.state[p]["scale"] = s
                p.copy_((x * s).view_as(p))
        self.start_info = dict(start_fp8_floored=fl_sum,
                               start_requant_codes_changed=requant / rtotal if rtotal else None)
        if start is not None and self.ticker:
            self.start_info["start_carry_violations"] = sviol
            self.start_info["start_carry_ties"] = ties / rtotal if rtotal else None
        if start is not None and getattr(self, "trim", False):
            self.start_info.update(leftover="trim", start_leftover_trimmed=trimmed / rtotal if rtotal else None)
        if start is not None:
            self.start_info.update(start_values_moved=changed, start_values=total, start_leftover_max=left_max)

    @torch.no_grad()
    def init_storage(self, start=None):
        """Round the pretrained weights to nearest 4-bit; the carry starts as the leftover (as side_gpt2.py). With a
        master copy, the copy starts as the pretrained weights."""
        if self.fp8 and (self.master or self.ticker):
            return self.init_storage_f8(start)
        assert start is None, "a GPTQ start needs --scales fp8"
        if self.master:
            for group in self.param_groups:
                for p in group["params"]:
                    self.state[p]["master"] = p.detach().clone().float()
                    p.copy_(quantize_rtn(p))
            return
        if not self.ticker:
            return
        for group in self.param_groups:
            for p in group["params"]:
                w_hat = quantize_rtn(p)
                s = block_scale(p)
                x_new = w_hat.view(p.size(0), -1, BLOCK) / s
                self.state[p]["carry"] = carry_code((p - w_hat).view_as(x_new) / s, x_new, self.L, self.gen)
                p.copy_(w_hat)

    @torch.no_grad()
    def direction(self, p, group):
        """The update before the learning rate (Muon: orthogonalised Nesterov momentum; AdamW: m^/(sqrt(v^)+eps))."""
        st = self.state[p]
        g = p.grad.float()
        if self.opt == "muon":
            beta = group["momentum"]
            buf = st.setdefault("momentum", torch.zeros_like(p))
            buf.lerp_(g, 1 - beta)
            u = g.lerp(buf, beta)  # Nesterov
            if self.ticker:
                buf.copy_(store_int8(buf, self.gen))
            return max(1, p.size(0) / p.size(1)) ** 0.5 * newton_schulz(u).to(p.dtype)
        b1, b2 = group["betas"]
        st["step"] = st.get("step", 0) + 1
        m = st.setdefault("m", torch.zeros_like(p))
        r = st.setdefault("r", torch.zeros_like(p))  # sqrt of the second moment
        m.lerp_(g, 1 - b1)
        v = (r.square() * b2).addcmul_(g, g, value=1 - b2)
        if self.ticker:
            m.copy_(store_int8(m, self.gen))
            r.copy_(store_fp8(v.sqrt()))
        else:
            r.copy_(v.sqrt())
        t = st["step"]
        return (m / (1 - b1 ** t)) / (r / math.sqrt(1 - b2 ** t) + group["eps"])

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                delta = -lr * self.direction(p, group)
                if wd:
                    delta.add_(self.state[p]["master"] if self.master else p, alpha=-lr * wd)
                self.upd_sq += delta.square().sum().item()
                self.upd_n += delta.numel()
                if self.fp8 and (self.master or self.ticker):
                    self.step_f8(p, delta)
                    continue
                if self.master:  # straight-through: the gradient at the 4-bit weights updates the fp32 copy
                    w = self.state[p]["master"].add_(delta)
                    w_hat = quantize_rtn(w)
                    x = p.view(p.size(0), -1, BLOCK) / block_scale(p)
                    x_new = w_hat.view_as(x) / block_scale(w)
                    self.changed += ((2 * x_new).round() != (2 * x).round()).sum().item()
                    self.total += p.numel()
                    p.copy_(w_hat)
                    continue
                if not self.ticker:
                    p.add_(delta)
                    continue
                st = self.state[p]
                s_old = block_scale(p)
                x = p.view(p.size(0), -1, BLOCK) / s_old
                k = st["carry"].float()
                up, dn = side_gaps(x)
                carry = (k / (2 * self.L) * torch.where(k > 0, up, dn) * s_old).view_as(p)
                w_tilde = p + delta + carry
                w_hat = quantize_rtn(w_tilde)
                s_new = block_scale(w_tilde)
                x_new = w_hat.view_as(x) / s_new
                st["carry"] = carry_code((w_tilde - w_hat).view_as(x) / s_new, x_new, self.L, self.gen)
                self.changed += ((2 * x_new).round() != (2 * x).round()).sum().item()
                self.total += p.numel()
                p.copy_(w_hat)

    @torch.no_grad()
    def step_f8(self, p, delta):
        """One step of a 4-bit arm in the final format (block scales are stored state, recomputed from the target).
        copy4: the fp32 master takes the step and the 4-bit weights are it rounded to nearest. ticker: as
        s2_gpt2.ticker_update_v2 with today's carry: target = weight + step + carry, nearest 4-bit value on the new
        scales, carry = leftover as k/(2L) of the gap on its side, rounded at random."""
        st = self.state[p]
        s_old = st["scale"]
        x = rtn_codes(p.view(p.size(0), -1, BLOCK) / s_old)  # exact codes (p = x * s_old up to float error)
        if self.master:
            w_tilde = st["master"].add_(delta)
        else:
            k = st["carry"].float()
            up, dn = side_gaps(x)
            w_tilde = (p.view_as(x) + delta.view_as(x) + k / (2 * self.L) * torch.where(k > 0, up, dn) * s_old
                       ).view_as(p)
        x_new, s_new, fl = quant_f8(w_tilde)
        if self.ticker:
            st["carry"], viol = carry_code_v(w_tilde.view_as(x) / s_new - x_new, x_new, self.L, self.gen)
            self.viol += int(viol)
        self.floored += int(fl)
        self.changed += (x_new != x).sum().item()
        self.total += p.numel()
        st["scale"] = s_new
        p.copy_((x_new * s_new).view_as(p))

    def read_f8(self):
        """Carry violations and FP8 scales at the floor, summed since the last read (final format only)."""
        out = (self.viol, self.floored)
        self.viol, self.floored = 0, 0
        return out

    def read(self):
        """Share of 4-bit codes changed per step (ticker only) and the root-mean-square of lr * update, since the
        last read."""
        out = (self.changed / self.total if self.total else None,
               math.sqrt(self.upd_sq / self.upd_n) if self.upd_n else None)
        self.changed, self.total, self.upd_sq, self.upd_n = 0, 0, 0.0, 0
        return out


def state_bytes_per_weight(arm, opt, carry_bits, fp8=False):
    """Training-state bytes per decoder-matrix weight (weights and optimizer state; gradients not counted)."""
    sc = (1 if fp8 else 4) / 16  # block scale bytes per weight (the one fp32 scale per matrix is not counted)
    if arm == "lora4":
        return 0.5 + sc  # frozen 4-bit weight + scale (the LoRA factors are counted separately)
    state = {"muon": 4, "adamw": 8}[opt]
    if arm == "float":
        return 4 + state
    if arm == "copy4":
        return 0.5 + sc + 4 + state  # 4-bit weight + scale, fp32 copy, fp32 state
    carry = 1 if carry_bits <= 8 else 2
    return 0.5 + sc + carry + {"muon": 1, "adamw": 2}[opt] + (4 / MBLOCK) * {"muon": 1, "adamw": 2}[opt]


# ---------------------------------------------------------------- model

def is_decoder_matrix(name, p):
    return ".layers." in name and name.endswith(".weight") and p.dim() == 2 and "mtp" not in name


def load_model(repo, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).to(device)
    model.config.use_cache = False
    return tok, model


def add_lora(model, rank, alpha, gen):
    """Freeze every parameter; put rank-r LoRA factors on each decoder matrix (frozen at 4-bit round-to-nearest, held
    as fp32 values on the grid like the ticker's). Names of the base weights do not change, so the merged weights can
    be copied into vLLM under the checkpoint names."""
    for p in model.parameters():
        p.requires_grad_(False)
    lora = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name and "mtp" not in name:
            w = mod.weight
            mod.weight = nn.Parameter(quantize_rtn(w.data), requires_grad=False)
            mod.lora_A = nn.Parameter(torch.empty(rank, w.size(1), device=w.device))
            nn.init.kaiming_uniform_(mod.lora_A, a=math.sqrt(5), generator=gen)
            mod.lora_B = nn.Parameter(torch.zeros(w.size(0), rank, device=w.device))
            mod.lora_scale = alpha / rank

            def forward(self, x):
                return F.linear(x, self.weight, self.bias) + \
                    F.linear(F.linear(x, self.lora_A), self.lora_B) * self.lora_scale

            mod.forward = types.MethodType(forward, mod)
            lora += [mod.lora_A, mod.lora_B]
    return lora


@torch.no_grad()
def merged_lora(mod):
    return mod.weight + mod.lora_scale * mod.lora_B @ mod.lora_A


def ckpt_name(name):
    """Trainer parameter name -> checkpoint name, as vLLM's loader expects (Qwen3.5 checkpoints are multimodal)."""
    if name.startswith("model.language_model.") or name.startswith("model.visual."):
        return name
    if name.startswith("model."):
        return "model.language_model." + name[len("model."):]
    return name


# ---------------------------------------------------------------- log-probabilities (trainer)

def _chunk_logprob(h, W, t):
    logits = (h @ W.T).float()
    return logits.gather(-1, t[:, None])[:, 0] - torch.logsumexp(logits, -1)


def token_logprobs(model, ids, comp_mask, amp, chunk=1024):
    """Log-probabilities of the completion tokens of right-padded sequences ids (B, T); comp_mask marks completion
    tokens. Logits are made a chunk at a time and not kept for the backward pass (checkpointed), since the vocabulary
    has 248k entries. Returns a flat tensor in row-major order of comp_mask[:, 1:]."""
    with amp():
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
        sel = comp_mask[:, 1:].bool()
        hs, ts = h[sel], ids[:, 1:][sel]
        W = model.get_output_embeddings().weight
        out = [checkpoint(_chunk_logprob, hs[i:i + chunk], W, ts[i:i + chunk], use_reentrant=False)
               for i in range(0, len(hs), chunk)]
    return torch.cat(out)


# ---------------------------------------------------------------- generators

class HFGen:
    """The trainer model's own generate (KV cache), left-padded batches."""

    def __init__(self, model, tok, amp, eos_ids, batch):
        self.model, self.tok, self.amp, self.eos, self.batch = model, tok, amp, eos_ids, batch

    @torch.no_grad()
    def generate(self, prompts, n, temperature, max_tokens):
        """prompts: lists of token ids. Returns per prompt a list of n (completion ids, generator logprobs or None,
        truncated)."""
        model, dev = self.model, next(self.model.parameters()).device
        model.eval()
        model.config.use_cache = True
        flat = [p for p in prompts for _ in range(n)]
        res = []
        pad = self.tok.pad_token_id
        for i in range(0, len(flat), self.batch):
            chunk = flat[i:i + self.batch]
            T = max(map(len, chunk))
            ids = torch.tensor([[pad] * (T - len(c)) + c for c in chunk], device=dev)
            att = torch.tensor([[0] * (T - len(c)) + [1] * len(c) for c in chunk], device=dev)
            kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature > 0 else \
                dict(do_sample=False)
            with self.amp():
                out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_tokens, pad_token_id=pad,
                                     eos_token_id=self.eos, repetition_penalty=1.0, **kw)
            for row in out[:, T:].tolist():
                comp = []
                for t in row:
                    comp.append(t)
                    if t in self.eos:
                        break
                truncated = comp[-1] not in self.eos if comp else True
                res.append((comp, None, truncated))
        model.config.use_cache = False
        model.train()
        return [res[j * n:(j + 1) * n] for j in range(len(prompts))]

    def load(self, named):
        pass  # the generator is the trainer


class VLLMGen:
    """vLLM in this process; the trainer's weights are copied in (bf16) after every optimizer step."""

    def __init__(self, repo, args, eos_ids):
        from vllm import LLM
        self.eos = eos_ids
        kw = dict(model=repo, dtype=args.vllm_dtype, gpu_memory_utilization=args.vllm_mem,
                  max_model_len=args.max_model_len, max_num_seqs=args.vllm_max_seqs, seed=args.seed,
                  enable_prefix_caching=False, generation_config="vllm", enforce_eager=args.vllm_eager)
        if getattr(args, "spec_mtp", 0):  # s3c: drafting with the model's multi-token-prediction layer
            kw.update(speculative_config=dict(method="mtp", num_speculative_tokens=args.spec_mtp),
                      disable_log_stats=False)
        try:
            self.llm = LLM(**kw, language_model_only=True)
        except TypeError:
            self.llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})
        self._model = None
        for path in ("llm_engine.model_executor.driver_worker.worker.model_runner.model",
                     "llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model",
                     "llm_engine.model_executor.driver_worker.model_runner.model"):
            obj = self.llm
            try:
                for a in path.split("."):
                    obj = getattr(obj, a)
                self._model = obj
                break
            except AttributeError:
                continue

    def spec_counts(self):
        """s3c: vLLM's running totals of drafts, drafted tokens and accepted tokens (None without drafting)."""
        try:
            ms = self.llm.get_metrics()
        except Exception:  # noqa: BLE001
            return None
        out = {}
        for m in ms:
            for k in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
                if m.name in (f"vllm:spec_decode_{k}", f"vllm:spec_decode_{k}_total"):
                    out[k] = out.get(k, 0) + float(getattr(m, "value", 0) or 0)
        return out or None

    def load(self, named):
        if self._model is not None:
            self._model.load_weights(named)  # one tensor at a time (s3)
        else:
            named = list(named)
            self.llm.apply_model(lambda m: m.load_weights(named))

    def generate(self, prompts, n, temperature, max_tokens):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens,
                            logprobs=0 if temperature > 0 else None, stop_token_ids=self.eos, detokenize=False)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        res = []
        for o in outs:
            row = []
            for c in o.outputs:
                ids = list(c.token_ids)
                lps = None
                if c.logprobs is not None:
                    lps = [d[t].logprob for d, t in zip(c.logprobs, ids)]
                row.append((ids, lps, not (ids and ids[-1] in self.eos)))
            res.append(row)
        return res


def model_runner(llm):
    """vLLM's model runner (in this process), whose reload_weights refreshes the weights in place."""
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


def ckpt_decoder_matrices(names_shapes):
    """Checkpoint names of the decoder matrices (as is_decoder_matrix on the trainer's names), in order."""
    return [n for n, shp in names_shapes if ".layers." in n and n.endswith(".weight") and len(shp) == 2
            and "mtp" not in n and "visual" not in n]


@torch.no_grad()
def write_nvfp4_checkpoint(repo, d, device):
    """A ModelOpt NVFP4 W4A16 checkpoint in d: the original's other files; every decoder matrix rounded to nearest in
    the trainer's format with one g per fused group (the trainer's round-to-nearest start); other tensors unchanged.
    Returns (decoder matrix names, info)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    t0 = time.time()
    if os.path.isdir(repo):
        snap = repo
    else:
        from huggingface_hub import snapshot_download
        snap = snapshot_download(repo)
    files = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
    where, shapes = {}, []
    for f in files:
        with safe_open(f, "pt") as fh:
            for n in fh.keys():
                where[n] = f
                shapes.append((n, fh.get_slice(n).get_shape()))
    mats = ckpt_decoder_matrices(shapes)
    groups = fused_groups(mats)
    q, maxerr = {}, 0.0
    for grp in groups:
        ws = []
        for n in grp:
            with safe_open(where[n], "pt") as fh:
                ws.append(fh.get_tensor(n).to(device, torch.float32))
        gs = group_g(ws)
        for n, w in zip(grp, ws):
            x, r8, g, _ = quant_f8_parts_g(w, gs)
            parts = to_modelopt(pack_codes(x), r8, g, tuple(w.shape))
            if len(q) < 4:
                maxerr = max(maxerr, float((modelopt_dense(*parts) - (x * (r8.float() * g)).view_as(w)).abs().max()))
            q[n] = tuple(t.to("cpu", copy=True) for t in parts)  # a group's members share g: one copy each
        del ws
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(snap):
        src = os.path.join(snap, f)
        if os.path.isfile(src) and not f.endswith(".safetensors") and f not in ("model.safetensors.index.json",
                                                                                "config.json"):
            shutil.copy(src, os.path.join(d, f))
    cfg = json.load(open(os.path.join(snap, "config.json")))
    cfg["quantization_config"] = dict(quant_method="modelopt", quant_algo="W4A16_NVFP4", group_size=16,
                                      ignore=NVFP4_IGNORE)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=2)
    for k, f in enumerate(files):
        out = {}
        with safe_open(f, "pt") as fh:
            for n in fh.keys():
                if n in q:
                    base = n[:-len(".weight")]
                    out[n], out[base + ".weight_scale"], out[base + ".weight_scale_2"] = q.pop(n)
                else:
                    out[n] = fh.get_tensor(n)
        save_file(out, os.path.join(d, f"model-{k + 1:05d}.safetensors"), metadata={"format": "pt"})
    assert not q
    return mats, dict(nvfp4_write_s=round(time.time() - t0, 1), nvfp4_matrices=len(mats),
                      nvfp4_groups_shared=sum(len(g) > 1 for g in groups), nvfp4_readback_max_err=maxerr)


class VLLM4Gen(VLLMGen):
    """vLLM running the trainer's 4-bit weights with its W4A16 NVFP4 kernel (s3b). Started from a checkpoint written
    from the original weights rounded as the trainer's start; load() refreshes it in place from the trainer's packed
    codes (reload_weights: the kernel's own copy is re-made, CUDA graphs stay valid)."""

    def __init__(self, repo, args, eos_ids):
        self.ckpt_mats, self.info = write_nvfp4_checkpoint(repo, args.ckpt_dir, "cuda" if torch.cuda.is_available()
                                                           else "cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the writer's cached blocks, before vLLM measures free memory
        t = time.time()
        super().__init__(args.ckpt_dir, args, eos_ids)
        self.info["vllm_load_s"] = round(time.time() - t, 1)
        self.runner = model_runner(self.llm)
        assert self.runner is not None, "vLLM's model runner is not reachable"
        model = self.runner.get_model()
        for n, mod in model.named_modules():
            if n.endswith("layers.0.mlp.gate_up_proj"):
                qm = getattr(mod, "quant_method", None)
                self.info["kernel"] = {k: type(v).__name__ for k, v in vars(qm).items()} if qm is not None else None
                break
        self.info["vllm_weight_gb"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9, 3)

        self.factory, self.split = None, False  # factory: main()'s synced4, for the fallback below

    def load(self, named):
        """All weights through reload_weights. If that fails (once), fall back for the rest of the run to two
        tested paths: the 4-bit matrices through reload_weights (W3k), the other weights through load_weights (s3_rl)."""
        if not self.split:
            try:
                self.runner.reload_weights(weights_iterator=named, is_checkpoint_format=True)
                self.info.setdefault("refresh_mode", "reload_weights, all")
                return
            except Exception as e:  # noqa: BLE001  (recorded; the fallback below is used from here on)
                self.info["full_reload_error"] = f"{type(e).__name__}: {e}"[:500]
                print("full reload failed, falling back:", self.info["full_reload_error"], flush=True)
                self.split = True
                self.info["refresh_mode"] = "reload_weights (4-bit matrices) + load_weights (the rest)"
        mats = set(self.ckpt_mats)
        is_mat = lambda n: n in mats or n.endswith(".weight_scale") or n.endswith(".weight_scale_2")  # noqa: E731
        self.runner.reload_weights(weights_iterator=(x for x in self.factory() if is_mat(x[0])),
                                   is_checkpoint_format=True)
        self.runner.get_model().load_weights((x for x in self.factory() if not is_mat(x[0])))


@torch.no_grad()
def gen_check(vgen, model, tok, amp, device, n=4, max_len=512):
    """The generator's log-probabilities of n fixed MATH texts (prompt + reference solution) against the trainer's:
    mean and largest |difference| per token (s3b)."""
    from vllm import SamplingParams
    import pyarrow.parquet as pq
    rows = pq.read_table(fetch(MATH_TRAIN_URL, "math_train.parquet")).to_pylist()
    seqs = []
    for r in rows:
        if len(r["solution"]) < 150:
            continue
        ids = (tok(build_prompt(tok, r["problem"]), add_special_tokens=False)["input_ids"] +
               tok(r["solution"], add_special_tokens=False)["input_ids"])[:max_len]
        seqs.append(ids)
        if len(seqs) == n:
            break
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
    outs = vgen.llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)
    diffs = []
    model.eval()
    for s, o in zip(seqs, outs):
        lv = torch.tensor([d[t].logprob for d, t in zip(o.prompt_logprobs[1:], s[1:])])
        ids = torch.tensor([s], device=device)
        cm = torch.ones_like(ids)
        cm[0, 0] = 0
        lt = token_logprobs(model, ids, cm, amp).float().cpu()
        diffs.append((lv - lt).abs())
    model.train()
    d = torch.cat(diffs)
    return dict(mean_abs=round(float(d.mean()), 5), max_abs=round(float(d.max()), 4), tokens=d.numel())


# ---------------------------------------------------------------- profile (s3b)

PROFILE_KINDS = [  # first match wins; the raw kernel list is saved too, so this sorting can be redone
    ("sampling and output", r"sampl|topk|top_k|argmax|exponential|gumbel|multinomial|logsumexp|log_softmax|"
                            r"cross_entropy|penalt"),
    ("linear attention", r"gated_delta|delta_rule|fused_recurrent|chunk_|causal_conv|conv1d|l2norm|"
                         r"solve_tril|wy_|kkt|mamba|ssm|gdn"),
    ("attention", r"flash|attn|attention|paged|fmha|reshape_and_cache|kv_cache|rotary|rope"),
    ("matmul", r"gemm|gemv|marlin|cutlass|cublas|nvjet|sm\d+_|matmul|mma|splitk|cutedsl"),
]


def _kernel_rows(prof):
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0)
        if t and t > 0:
            rows.append((e.key, int(e.count), float(t)))  # microseconds
    rows.sort(key=lambda r: -r[2])
    return rows


def _by_kind(rows):
    out = {}
    for name, _, us in rows:
        k = next((k for k, rx in PROFILE_KINDS if re.search(rx, name, re.I)), "other")
        out[k] = out.get(k, 0.0) + us / 1e6
    return {k: round(v, 4) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def profiled(fn):
    """Run fn under the GPU profiler. Returns (fn's result, {wall_s, kernel_s, by_kind, top kernels, rows})."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    t = time.time()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        r = fn()
        torch.cuda.synchronize()
    wall = time.time() - t
    rows = _kernel_rows(prof)
    return r, dict(wall_s=round(wall, 3), kernel_s=round(sum(x[2] for x in rows) / 1e6, 4), by_kind=_by_kind(rows),
                   top=[[n[:200], c, round(us / 1e3, 3)] for n, c, us in rows[:300]])


def decode_probe(vgen, prompts, n_tok):
    from vllm import SamplingParams
    sp = SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=n_tok, ignore_eos=True, detokenize=False)
    torch.cuda.synchronize()
    t = time.time()
    vgen.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
    torch.cuda.synchronize()
    return time.time() - t


# ---------------------------------------------------------------- eval

def evaluate(gen, tok, test_prompts, test, max_tokens):
    """Greedy accuracy on the test questions; per-question correctness as a string of 0/1."""
    t0 = time.time()
    outs = gen.generate(test_prompts, 1, 0.0, max_tokens)
    correct, lens, trunc = [], [], 0
    for (ids, _, tr), ex in zip((o[0] for o in outs), test):
        correct.append(int(reward(tok.decode(ids, skip_special_tokens=True), ex["gold"])))
        lens.append(len(ids))
        trunc += tr
    n = len(correct)
    acc = sum(correct) / n
    return dict(acc=round(acc, 5), se=round(math.sqrt(acc * (1 - acc) / n), 5), n=n,
                mean_len=round(sum(lens) / n, 1), truncated=round(trunc / n, 4), eval_s=round(time.time() - t0, 1),
                correct="".join(map(str, correct)))


# ---------------------------------------------------------------- main

STAGE = dict(now="start", oom_path=None)  # s3c: where the run is, for the out-of-memory record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("float", "ticker", "copy4"), required=True)
    ap.add_argument("--task", choices=("gsm8k", "math"), default="gsm8k",
                    help="gsm8k: GSM8K train / test (1,319); math: MATH train (7,500) / MATH-500")
    ap.add_argument("--opt", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--gen", choices=("hf", "vllm", "vllm4"), default="hf",
                    help="vllm4 (s3b): vLLM with the W4A16 NVFP4 kernel on the trainer's packed 4-bit weights")
    ap.add_argument("--ckpt-dir", default="/tmp/s3c_nvfp4", help="--gen vllm4: where the 4-bit checkpoint is written")
    ap.add_argument("--state-dir", default="", help="s3d: training state for resuming (empty: no state saved)")
    ap.add_argument("--ckpt-every", type=int, default=25, help="s3d: write the state every this many steps")
    ap.add_argument("--nan-at", type=int, default=0, help="s3d checks: step K's loss is made NaN (tests the guard)")
    ap.add_argument("--crash-after", type=int, default=0, help="s3d checks: exit 17 after step K's state is written")
    ap.add_argument("--offload", action="store_true",
                    help="s3e, copy4 only: the fp32 master and momentum in main memory, copied to the GPU per matrix")
    ap.add_argument("--profile-step", type=int, default=0,
                    help="s3b: profile this step (training, optimizer and refresh, a short decode); 0 = none")
    ap.add_argument("--max-gen-gap", type=float, default=0.1,
                    help="s3b: stop (exit 5) if the generator's start log-probabilities differ from the trainer's by "
                         "more than this on average")
    ap.add_argument("--carry-bits", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-6, help="AdamW lr (matrices with --opt adamw, and the rest)")
    ap.add_argument("--muon-lr", type=float, default=2e-5)
    ap.add_argument("--lora-lr", type=float, default=1e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--questions", type=int, default=64, help="questions per step")
    ap.add_argument("--answers", type=int, default=8, help="answers per question")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--eval-max-new-tokens", type=int, default=1024)
    ap.add_argument("--eval-n", type=int, default=0, help="test questions to score (0: all 1,319)")
    ap.add_argument("--eval-every", type=int, default=0, help="also evaluate every this many steps (0: start, end)")
    ap.add_argument("--no-eval", action="store_true", help="skip the evals (timing runs)")
    ap.add_argument("--seed", type=int, default=1, help="seeds the question order, sampling and random rounding")
    ap.add_argument("--micro-tokens", type=int, default=16384, help="tokens per training forward pass")
    ap.add_argument("--bucket", type=int, default=256,
                    help="s3c: micro-batch lengths rounded up to a multiple of this, rows filled to micro_tokens // "
                         "length, one warm-up per shape before step 1 (0: s3b's batching, no warm-up)")
    ap.add_argument("--no-weight-cache", action="store_true", help="s3c: rebuild matrices at every use, as s3b")
    ap.add_argument("--spec-mtp", type=int, default=0, help="s3c: vLLM drafts this many tokens with the MTP layer")
    ap.add_argument("--gen-batch", type=int, default=256, help="sequences per HF generate call")
    ap.add_argument("--vllm-mem", type=float, default=0.35, help="share of GPU memory vLLM may take")
    ap.add_argument("--vllm-max-seqs", type=int, default=256)
    ap.add_argument("--vllm-eager", action="store_true")
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto",
                    help="autocast dtype (auto: bf16 on GPUs that have it, else fp16)")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0: torch's default)")
    ap.add_argument("--time-limit", type=float, default=0, help="stop training after this many minutes (0: none)")
    ap.add_argument("--fake-reward", action="store_true", help="smoke tests only: reward is a coin flip")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--scales", choices=("fp8", "fp32"), default="fp8",
                    help="block scales of the 4-bit arms: fp8 = the final format (W1c), fp32 = p5_rl.py's")
    ap.add_argument("--start", choices=("rtn", "gptq"), default="rtn",
                    help="4-bit start: round to nearest (as P5) or the weights in --start-file (GPTQ)")
    ap.add_argument("--leftover", choices=("full", "trim"), default="full",
                    help="GPTQ start: carry / master from GPTQ's corrected values as they are (full), or trimmed so the "
                         "block scales cannot change at step 1: none on each block's largest value, and each leftover "
                         "capped at half a gap (ticker; Wave 2d) or 0.4999 of a gap (copy4) (trim)")
    ap.add_argument("--start-file", default="", help="from s2g_gptq_qwen.py --save-start (4-bit and corrected values)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hash-log", action="store_true",
                    help="check runs: log per step a SHA-256 of the matrices' weights, carry, momentum and master")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "s3"))
    ap.add_argument("--storage", choices=("packed", "fp32"), default="packed",
                    help="4-bit arms: packed codes, scales and state (s3) or s2h_rl.py's fp32 tensors (for the check)")
    ap.add_argument("--tripwire5", type=float, default=0.0,
                    help="Wave 2d: stop (exit 4, no final exam) if the share of 4-bit values changed at step 5 is "
                         "below this (a tenth of P5's own arm at step 5); 0 = off")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    STAGE["oom_path"] = os.path.join(args.out, f"s3d_{args.arm}_{args.gen}{'_mtp' + str(args.spec_mtp) if args.spec_mtp else ''}"
                                               f"_s{args.seed}{args.tag}_oom.json")
    STAGE["now"] = "setup"
    assert args.scales == "fp8", "s3_rl.py runs the final format only"
    packed = args.arm in ("ticker", "copy4") and args.storage == "packed"
    if packed:
        assert args.opt == "muon", "the packed storage implements Muon only"
    assert not args.offload or (packed and args.arm == "copy4"), "--offload is for the packed copy4 arm only"
    if args.gen == "vllm4":
        assert packed, "--gen vllm4 runs the packed 4-bit arms"
    if args.arm == "lora4":
        args.opt = "adamw"  # QeRL-style LoRA trains its factors with AdamW
        assert args.scales == "fp32", "lora4 is not part of Wave 2; it runs only in p5_rl.py's format"
    if args.start == "gptq":
        assert args.arm in ("ticker", "copy4") and args.scales == "fp8" and args.start_file, \
            "a GPTQ start is for the 4-bit arms in the final format, with --start-file"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False  # as p1_paper_gpt2.py: TF32 changed results on an A100
    if args.dtype == "auto":
        args.dtype = "bf16" if device == "cpu" or torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    adt = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    args.vllm_dtype = "bfloat16" if args.dtype == "bf16" else "float16"
    amp = (lambda: torch.autocast(device, dtype=adt))
    gen_rng = torch.Generator(device).manual_seed(1000 + args.seed)  # random rounding and LoRA init
    data_rng = torch.Generator().manual_seed(args.seed)

    global TASK
    TASK = args.task
    train, test = (load_math("train"), load_math("test")) if args.task == "math" else (load_gsm8k("train"), load_gsm8k("test"))
    if args.eval_n:
        test = test[:args.eval_n]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    eos_ids = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None})
    enc = lambda q: tok(build_prompt(tok, q), add_special_tokens=False)["input_ids"]  # noqa: E731
    test_prompts = [enc(ex["q"]) for ex in test]

    STAGE["now"] = "vLLM load"
    vgen = (VLLMGen(args.model, args, eos_ids) if args.gen == "vllm" else
            VLLM4Gen(args.model, args, eos_ids) if args.gen == "vllm4" else None)  # before the trainer takes memory
    STAGE["now"] = "trainer load"
    tok, model = load_model(args.model, "cpu" if packed else device)
    orig_order = [n for n, _ in model.named_parameters()]
    if packed:  # each decoder matrix becomes an empty PackedLinear on the device; its fp32 weight stays on the CPU
        mat_names = [n for n, p in model.named_parameters() if is_decoder_matrix(n, p)]
        cpu_w, pl = {}, {}
        for n in mat_names:
            parent, _, leaf = n[:-len(".weight")].rpartition(".")
            old = model.get_submodule(n[:-len(".weight")])
            assert type(old) is nn.Linear, (n, type(old))
            cpu_w[n] = old.weight.data
            pl[n] = PackedLinear(old.out_features, old.in_features, old.bias, device)
            setattr(model.get_submodule(parent), leaf, pl[n])
        model.to(device)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names = {p: n for n, p in model.named_parameters()}
    mats = [p for n, p in model.named_parameters() if is_decoder_matrix(n, p)]
    lang = [p for n, p in model.named_parameters() if not n.startswith("model.visual") and not n.startswith("mtp")]
    rest = [p for p in lang if not any(p is m for m in mats)]
    for n, p in model.named_parameters():
        if n.startswith("model.visual") or n.startswith("mtp"):
            p.requires_grad_(False)
    if packed:  # the matrices in checkpoint order, and every language parameter in s2h_rl.py's order (the clip list)
        mats = [pl[n] for n in mat_names]
        names.update({pl[n]: n for n in mat_names})
        byname = dict(model.named_parameters())
        lang = [pl[n] if n in pl else byname[n] for n in orig_order
                if not n.startswith("model.visual") and not n.startswith("mtp")]

    mopt, opts, lora_mods = None, [], []
    if args.arm == "lora4":
        lora = add_lora(model, args.lora_rank, args.lora_alpha, gen_rng)
        lora_mods = [m for m in model.modules() if hasattr(m, "lora_A")]
        names = {p: n for n, p in model.named_parameters()}  # the frozen 4-bit weights are new Parameters
        opts.append(torch.optim.AdamW(lora, lr=args.lora_lr, weight_decay=args.weight_decay))
        trainable = lora
    else:
        if packed:
            mopt = PackedOpt(mats, lr=args.muon_lr, gen=gen_rng, ticker=args.arm == "ticker",
                             carry_bits=args.carry_bits, weight_decay=args.weight_decay)
            mopt.offload = args.offload
        else:
            mopt = MatrixOpt(mats, lr=args.muon_lr if args.opt == "muon" else args.lr, gen=gen_rng, opt=args.opt,
                             ticker=args.arm == "ticker", carry_bits=args.carry_bits,
                             weight_decay=args.weight_decay, master=args.arm == "copy4", fp8=args.scales == "fp8")
        start = None
        if args.start == "gptq":
            sd = torch.load(args.start_file, map_location="cpu")
            assert set(sd) == {"q", "corrected"}, "the start file must come from s2g_gptq_qwen.py --save-start"
            assert set(sd["q"]) == set(sd["corrected"]) == {names[p] for p in mats}, \
                "the start file must hold exactly the decoder matrices"
            start = {p: (sd["q"][names[p]], sd["corrected"][names[p]]) for p in mats}
            del sd
        mopt.trim = args.leftover == "trim"
        if packed:  # s3b: the matrices vLLM fuses share one g
            by_ck = {ckpt_name(names[m]): m for m in mats}
            mopt.groups = [[by_ck[n] for n in grp] for grp in fused_groups(list(by_ck))]
            if args.gen == "vllm4":
                assert set(vgen.ckpt_mats) == set(by_ck), "the 4-bit checkpoint's matrices must be the trainer's"
            mopt.init_storage(lambda m: cpu_w.pop(names[m]).to(device, torch.float32), start)
            assert not cpu_w
        else:
            mopt.init_storage(start)
        del start
        opts += [mopt, torch.optim.AdamW(rest, lr=args.lr, weight_decay=args.weight_decay)]
        trainable = lang
    # fp16 only (GPUs without bf16): loss scaling, starting low because the token-mean loss is small
    scaler = torch.amp.GradScaler(device, init_scale=2.0 ** 10, enabled=args.dtype == "fp16")

    def synced():
        """The weights the generator needs, under checkpoint names, in bf16 (fp16 on GPUs without bf16)."""
        if args.arm == "lora4":
            return [(ckpt_name(names[m.weight]), merged_lora(m).to(adt)) for m in lora_mods]
        return ((ckpt_name(names[p]), (p.dense() if isinstance(p, PackedLinear) else p.detach()).to(adt))
                for p in lang)  # one tensor at a time (s3)

    def synced4():
        """s3b, --gen vllm4: the trainer's packed matrices in ModelOpt NVFP4 form, the other weights in bf16, under
        checkpoint names, one tensor at a time, layer by layer."""
        for p in lang:
            n = ckpt_name(names[p])
            if isinstance(p, PackedLinear):
                w, ws, g = to_modelopt(p.codes, p.r8, p.g, p.shape)
                base = n[:-len(".weight")]
                yield n, w
                yield base + ".weight_scale", ws
                yield base + ".weight_scale_2", g
            else:
                yield n, p.detach().to(adt)

    sync = synced4 if args.gen == "vllm4" else synced
    if args.gen == "vllm4":
        vgen.factory = synced4
    gen = vgen if vgen is not None else HFGen(model, tok, amp, eos_ids, args.gen_batch)
    use_cache = packed and not args.no_weight_cache

    @torch.no_grad()
    def set_cache():
        """s3c: each matrix rebuilt once and cast as autocast would (fp32 -> adt)."""
        if use_cache:
            for m in mats:
                m.cache = m.dense().to(adt)

    def drop_cache():
        for m in mats:
            if isinstance(m, PackedLinear):
                m.cache = None

    def blen(sq):
        L = len(sq[0]) + len(sq[1])
        return -(-L // args.bucket) * args.bucket if args.bucket else L

    def micro_batches(seqs):
        """s3c: s3b's greedy micro-batches (sequences sorted by length); with --bucket, lengths rounded up and rows
        filled to micro_tokens // length. Yields (sequences, rows, length)."""
        i = 0
        while i < len(seqs):
            j = i + 1
            while j < len(seqs) and (j - i + 1) * blen(seqs[j]) <= args.micro_tokens:
                j += 1
            mb = seqs[i:j]
            T = max(blen(x) for x in mb)
            n_rows = max(len(mb), args.micro_tokens // T) if args.bucket else len(mb)
            yield mb, n_rows, T
            i = j

    warmup_s, warm_shapes = None, []
    if args.bucket:  # s3c: one forward and backward per training shape, zero loss, so kernels are tuned before step 1
        STAGE["now"] = "warm-up"
        tw = time.time()
        top = -(-args.max_model_len // args.bucket) * args.bucket
        warm_shapes = [(max(1, args.micro_tokens // T), T) for T in range(args.bucket, top + 1, args.bucket)]
        set_cache()
        model.train()
        for n_rows, T in warm_shapes:
            ids = torch.full((n_rows, T), tok.pad_token_id, dtype=torch.long, device=device)
            cm = torch.zeros((n_rows, T), dtype=torch.long, device=device)
            cm[:, T // 2:] = 1
            (token_logprobs(model, ids, cm, amp).sum() * 0.0).backward()
        drop_cache()
        for o in opts:
            o.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.grad = None
        if device == "cuda":
            torch.cuda.synchronize()
        warmup_s = round(time.time() - tw, 1)
        print("warm-up", warmup_s, "s,", len(warm_shapes), "shapes", flush=True)
    start_check = None
    if vgen is not None and args.arm != "float":
        STAGE["now"] = "start refresh"
        t = time.time()
        vgen.load(sync())  # the generator starts from the arm's own 4-bit weights
        if device == "cuda":
            torch.cuda.synchronize()
        start_refresh_s = round(time.time() - t, 3)
        start_check = dict(gen_check(vgen, model, tok, amp, device), refresh_s=start_refresh_s)
        print("start_gen_check", start_check, flush=True)
        if start_check["mean_abs"] > args.max_gen_gap:
            print(f"STOP: the generator differs from the trainer by {start_check['mean_abs']} on average", flush=True)
            sys.exit(5)

    # s3d: the training state (saved every --ckpt-every steps, restored at start if it exists)
    sd_path = os.path.join(args.state_dir, "state.pt") if args.state_dir else ""
    trn_params = [(names[p], p) for p in trainable if not isinstance(p, PackedLinear)]
    resumes, start_it, resumed = [], 0, None

    def state_save(step_done, rows, evals):
        t = time.time()
        st = dict(step=step_done, rows=rows, evals=evals, arm=args.arm, seed=args.seed, resumes=resumes, order_fp=order_fp,
                  params={n: p.detach() for n, p in trn_params},
                  packed={names[m]: (m.codes, m.r8, m.g) for m in mats} if packed else None,
                  mopt=[dict(mopt.state[m]) for m in mats] if mopt is not None else None,
                  adamw=opts[-1].state_dict(),
                  rng=dict(gen=gen_rng.get_state(), data=data_rng.get_state(), cpu=torch.get_rng_state(),
                           cuda=torch.cuda.get_rng_state_all() if device == "cuda" else None))
        os.makedirs(args.state_dir, exist_ok=True)
        torch.save(st, sd_path + ".tmp")
        os.replace(sd_path + ".tmp", sd_path)  # a crash while writing keeps the previous state
        return round(time.time() - t, 1)

    # s3e: the question order is drawn here, before a saved random state is restored (s3d drew it after)
    order = torch.randperm(len(train), generator=data_rng).tolist()
    import hashlib
    order_fp = hashlib.sha256(json.dumps(order).encode()).hexdigest()[:16]  # s3e: saved with the state, checked on resume
    print("question order", order_fp, flush=True)
    if sd_path and os.path.exists(sd_path):
        STAGE["now"] = "resume"
        t = time.time()
        st = torch.load(sd_path, map_location="cpu", mmap=True, weights_only=False)
        assert st["arm"] == args.arm and st["seed"] == args.seed, "the saved state is another run's"
        on = lambda v: v.to(device) if torch.is_tensor(v) else v  # noqa: E731
        with torch.no_grad():
            byn = dict(trn_params)
            assert set(st["params"]) == set(byn), "the saved state holds other weights"
            for n, v in st["params"].items():
                byn[n].data.copy_(v)
            if packed:
                for m in mats:
                    c, r8, g = st["packed"][names[m]]
                    m.codes, m.r8, m.g = on(c), on(r8), on(g)
            if mopt is not None:
                for m, sm in zip(mats, st["mopt"]):
                    mopt.state[m] = {k: (mopt.home(v) if getattr(mopt, "offload", False) and k in ("master", "momentum")
                                         else on(v)) for k, v in sm.items()}
        opts[-1].load_state_dict(st["adamw"])
        gen_rng.set_state(st["rng"]["gen"].cpu())
        data_rng.set_state(st["rng"]["data"].cpu())
        torch.set_rng_state(st["rng"]["cpu"].cpu())
        if device == "cuda" and st["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in st["rng"]["cuda"]])
        start_it, rows0, evals0 = st["step"], st["rows"], st["evals"]
        resumes = list(st.get("resumes", []))
        saved_fp = st.get("order_fp")
        del st
        if vgen is not None:  # the generator gets the restored weights (every arm, float included)
            vgen.load(sync())
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        resumed = dict(step=start_it, order_same=saved_fp == order_fp, load_s=round(time.time() - t, 1), time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        resumes.append(resumed)
        print("resumed", resumed, flush=True)

    os.makedirs(args.out, exist_ok=True)
    cb = f"_c{args.carry_bits}" if args.arm == "ticker" else ""
    four = args.arm != "float"
    fmt = f"_{args.scales}_{args.start}" if four else ""
    st_tag = "_st32" if four and args.storage == "fp32" else ""
    stem = os.path.join(args.out, f"s3e_{args.arm}_{args.opt}{cb}{fmt}{st_tag}_{args.gen}{'_mtp' + str(args.spec_mtp) if args.spec_mtp else ''}{'_math' if args.task == 'math' else ''}_s{args.seed}{args.tag}")
    log = open(stem + ".jsonl", "a" if resumed else "w")
    import transformers
    if packed:
        held, held_n = mopt.held_bytes()
    else:
        held = sum(nbytes(p) + sum(nbytes(t) for t in (mopt.state[p].values() if mopt else []) if torch.is_tensor(t))
                   for p in mats)
        held_n = sum(p.numel() for p in mats)
    header = dict(study="W3", script="s3e_rl.py", offload=args.offload, bucket=args.bucket, micro_tokens=args.micro_tokens,
                  weight_cache=packed and not args.no_weight_cache, spec_mtp=args.spec_mtp or None, storage=args.storage if four else None, scales=args.scales if four else None,
                  start=args.start if four else "bf16", start_file=args.start_file or None,
                  **(mopt.start_info if mopt is not None else {}), arm=args.arm, opt=args.opt, model=args.model, gen=args.gen,
                  carry_bits=args.carry_bits if args.arm == "ticker" else None, lr=args.lr, muon_lr=args.muon_lr,
                  lora_lr=args.lora_lr if args.arm == "lora4" else None, lora_rank=args.lora_rank,
                  lora_alpha=args.lora_alpha, weight_decay=args.weight_decay, clip=args.clip, seed=args.seed,
                  steps=args.steps, questions=args.questions, answers=args.answers, temperature=args.temperature,
                  max_new_tokens=args.max_new_tokens, eval_max_new_tokens=args.eval_max_new_tokens,
                  eval_n=len(test), task=args.task, instruction=MATH_INSTRUCTION if args.task == "math" else INSTRUCTION, dtype=args.dtype, device=device,
                  gpu=torch.cuda.get_device_name() if device == "cuda" else None, torch=torch.__version__,
                  transformers=transformers.__version__,
                  vllm=__import__("vllm").__version__ if vgen is not None else None,
                  decoder_matrix_weights=sum(p.numel() for p in mats),
                  trainable_params=sum(p.numel() for p in trainable),
                  state_bytes_per_weight=state_bytes_per_weight(args.arm, args.opt, args.carry_bits,
                                                                args.scales == "fp8"),
                  state_bytes_held=round(held / held_n, 5), grad_bytes_held=4.0,
                  state_bytes_on_gpu=round(mopt.held_bytes(gpu_only=True)[0] / held_n, 5) if packed else None,
                  setup_peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device == "cuda" else None,
                  fused_groups=sum(len(g) > 1 for g in mopt.groups) if packed else None,
                  start_gen_check=start_check, profile_step=args.profile_step or None,
                  warmup_s=warmup_s, warm_shapes=warm_shapes,
                  **(vgen.info if args.gen == "vllm4" else {}))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()  # the training peak (steps, exams) from here
    try:
        import fla  # noqa: F401
        header["fla"] = getattr(fla, "__version__", "yes")
    except ImportError:
        header["fla"] = None
    print(json.dumps(header), flush=True)

    def write(row):
        print(json.dumps({k: v for k, v in row.items() if k != "correct"}), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    evals, rows = ([], []) if resumed is None else (evals0, rows0)
    tripped, nonfinite = False, False
    t_start = time.time()
    if resumed is not None:
        write(dict(kind="resume", **resumed))
    if not args.no_eval and resumed is None:
        e = dict(step=0, **evaluate(gen, tok, test_prompts, test, args.eval_max_new_tokens))
        evals.append(e)
        write(dict(e, kind="eval"))
    for it in range(start_it, args.steps):
        t0 = time.time()
        qi = [order[(it * args.questions + j) % len(order)] for j in range(args.questions)]
        prompts = [enc(train[i]["q"]) for i in qi]
        STAGE["now"] = f"step {it + 1} generation"
        sc0 = vgen.spec_counts() if args.spec_mtp else None
        outs = gen.generate(prompts, args.answers, args.temperature, args.max_new_tokens)
        sc1 = vgen.spec_counts() if args.spec_mtp else None
        if device == "cuda":
            torch.cuda.synchronize()
        t_gen = time.time() - t0

        # rewards and group-normalised advantages
        seqs, rewards, n_tok, n_trunc, lens = [], [], 0, 0, []
        for p, i, group in zip(prompts, qi, outs):
            r = torch.tensor([reward(tok.decode(c, skip_special_tokens=True), train[i]["gold"]) for c, _, _ in group])
            if args.fake_reward:
                r = (torch.rand(len(group), generator=data_rng) < 0.5).float()
            rewards.append(r)
            adv = (r - r.mean()) / (r.std(unbiased=True) + 1e-4) if len(r) > 1 else r * 0
            for (c, lp, tr), a in zip(group, adv.tolist()):
                lens.append(len(c))
                n_trunc += tr
                n_tok += len(c)
                if a != 0 and len(c):
                    seqs.append((p, c, a, lp))
        R = torch.stack(rewards)
        # policy gradient, token mean over all completion tokens of the step; sequences with zero advantage add no
        # gradient and are skipped
        t1 = time.time()
        prof_here = bool(args.profile_step) and it + 1 == args.profile_step and device == "cuda"
        seqs.sort(key=lambda s: len(s[0]) + len(s[1]))
        train_tokens = sum(len(p) + len(c) for p, c, _, _ in seqs)
        if prof_here:
            from torch.profiler import ProfilerActivity, profile
            torch.cuda.synchronize()
            prof_t = time.time()
            prof_cm = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            prof_cm.__enter__()
        loss_sum, gaps = 0.0, []
        n_mb, pad_tokens = 0, 0
        STAGE["now"] = f"step {it + 1} training"
        model.train()
        if seqs:
            set_cache()
        for mb, n_rows, T in micro_batches(seqs):
            n_mb += 1
            pad_tokens += n_rows * T - sum(len(p) + len(c) for p, c, _, _ in mb)
            ids = torch.full((n_rows, T), tok.pad_token_id, dtype=torch.long)
            cm = torch.zeros((n_rows, T), dtype=torch.long)
            for k, (p, c, _, _) in enumerate(mb):
                ids[k, :len(p) + len(c)] = torch.tensor(p + c)
                cm[k, len(p):len(p) + len(c)] = 1
            ids, cm = ids.to(device), cm.to(device)
            lp = token_logprobs(model, ids, cm, amp)
            adv = torch.cat([torch.full((len(c),), a) for _, c, a, _ in mb]).to(device)
            loss = -(adv * lp).sum() / max(1, n_tok)
            scaler.scale(loss).backward()
            loss_sum += loss.item()
            if mb[0][3] is not None:  # generator log-probabilities (vLLM): the generator-trainer gap
                lg = torch.tensor([x for _, _, _, l in mb for x in l], device=device)
                lt = lp.detach().float()
                gaps.append(torch.stack([(lg - lt).sum(), (lg.exp() - lt.exp()).abs().sum(),
                                         (lg - lt).abs().max(), torch.tensor(float(len(lt)), device=device)]))
        drop_cache()
        if args.nan_at and it + 1 == args.nan_at:  # s3d checks only
            loss_sum = float("nan")
        if device == "cuda":
            torch.cuda.synchronize()
        t_train = time.time() - t1
        if prof_here:
            prof_cm.__exit__(None, None, None)
            rows_k = _kernel_rows(prof_cm)
            prof_out = dict(train=dict(wall_s=round(time.time() - prof_t, 3),
                                       kernel_s=round(sum(x[2] for x in rows_k) / 1e6, 4), by_kind=_by_kind(rows_k),
                                       tokens=train_tokens, seqs=len(seqs),
                                       top=[[n[:200], c, round(us / 1e3, 3)] for n, c, us in rows_k[:300]]))
            del prof_cm, rows_k

        STAGE["now"] = f"step {it + 1} optimizer"
        t2 = time.time()
        gn = 0.0
        t_ref = None
        if seqs:  # else every group had equal rewards: no gradient, no step
            def opt_step():
                for o in opts:
                    scaler.unscale_(o)
                gn_ = torch.nn.utils.clip_grad_norm_([p for p in trainable if p.grad is not None], args.clip).item()
                if not (math.isfinite(gn_) and math.isfinite(loss_sum)):  # s3d: a bad step is not applied
                    for o in opts:
                        o.zero_grad(set_to_none=True)
                    for p in trainable:
                        p.grad = None
                    return gn_, False
                for o in opts:
                    scaler.step(o)
                scaler.update()
                for o in opts:
                    o.zero_grad(set_to_none=True)
                return gn_, True

            def refresh():
                if device == "cuda":
                    torch.cuda.synchronize()
                tr = time.time()
                vgen.load(sync())
                if device == "cuda":
                    torch.cuda.synchronize()
                return time.time() - tr

            if prof_here:
                (gn, applied), prof_out["optimizer"] = profiled(opt_step)
                if vgen is not None and applied:
                    t_ref, prof_out["refresh"] = profiled(refresh)
            else:
                gn, applied = opt_step()
                if vgen is not None and applied:
                    t_ref = refresh()
            nonfinite = not applied
        changed, upd_rms = mopt.read() if mopt is not None else (None, None)
        viol, floored = mopt.read_f8() if mopt is not None and mopt.fp8 and four else (None, None)
        if device == "cuda":
            torch.cuda.synchronize()
        t_opt = time.time() - t2

        hashes = state_hashes(mopt, mats, packed) if args.hash_log else None
        row = dict(step=it + 1, reward=round(R.mean().item(), 4),
                   solved_any=round((R.max(1).values > 0).float().mean().item(), 4),
                   zero_var=round((R.std(1) == 0).float().mean().item(), 4), loss=round(loss_sum, 6),
                   grad_norm=round(gn, 4), mean_len=round(sum(lens) / len(lens), 1),
                   truncated=round(n_trunc / len(lens), 4), trained_seqs=len(seqs), changed=changed,
                   update_rms=upd_rms, gen_s=round(t_gen, 2), train_s=round(t_train, 2), opt_sync_s=round(t_opt, 2),
                   refresh_s=round(t_ref, 3) if t_ref is not None else None, train_tokens=train_tokens,
                   profiled=prof_here or None, micro_batches=n_mb, pad_tokens=pad_tokens,
                   step_s=round(time.time() - t0, 2),
                   mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device == "cuda" else None)
        if viol is not None:
            row.update(carry_violations=viol if args.arm == "ticker" else None, fp8_floored=floored)
        if hashes is not None:
            row["hash"] = hashes
        if sc0 is not None and sc1 is not None:
            d = {k: sc1.get(k, 0) - sc0.get(k, 0) for k in sc1}
            row.update(spec_drafts=d.get("num_drafts"), spec_draft_tokens=d.get("num_draft_tokens"),
                       spec_accepted=d.get("num_accepted_tokens"),
                       spec_accept_len=round(1 + d["num_accepted_tokens"] / d["num_drafts"], 4)
                       if d.get("num_drafts") else None,
                       spec_accept_rate=round(d["num_accepted_tokens"] / d["num_draft_tokens"], 4)
                       if d.get("num_draft_tokens") else None)
        if gaps:
            g = torch.stack(gaps).sum(0)
            row.update(gen_minus_train_logp=round((g[0] / g[3]).item(), 5),
                       prob_gap_mean=round((g[1] / g[3]).item(), 5), logp_gap_max=round(g[2].item(), 4))
        rows.append(row)
        write(row)
        if prof_here and vgen is not None:  # a short decode at a typical length: prefill only, then prefill + 256
            long = [p + c[:448] for p, group in zip(prompts, outs) for c, _, _ in group if len(c) >= 448]
            ext = [long[i % len(long)] for i in range(256)] if long else [p for p in prompts for _ in range(8)]
            decode_probe(vgen, ext, 1)  # warm
            a = decode_probe(vgen, ext, 1)
            b = decode_probe(vgen, ext, 257)
            _, pa = profiled(lambda: decode_probe(vgen, ext, 1))
            _, pb = profiled(lambda: decode_probe(vgen, ext, 257))
            kinds = sorted(set(pa["by_kind"]) | set(pb["by_kind"]))
            prof_out["decode"] = dict(answers=len(ext), context_mean=round(sum(map(len, ext)) / len(ext), 1),
                                      prefill_s=round(a, 3), prefill_plus_256_s=round(b, 3),
                                      decode_tok_per_s=round(256 * len(ext) / max(1e-9, b - a)),
                                      by_kind_decode_256=dict((k, round(pb["by_kind"].get(k, 0) - pa["by_kind"].get(k, 0), 4))
                                                              for k in kinds),
                                      prefill_profile=pa, prefill_plus_256_profile=pb)
        if prof_here:
            prof_out.update(step=it + 1, row=row)
            json.dump(prof_out, open(stem + "_profile.json", "w"), indent=1)
            print("PROFILE", json.dumps({k: (v.get("by_kind") if isinstance(v, dict) else v)
                                         for k, v in prof_out.items() if k != "row"}), flush=True)
            if "decode" in prof_out:
                print("PROFILE decode", json.dumps({k: v for k, v in prof_out["decode"].items()
                                                    if not k.endswith("_profile")}), flush=True)
        if nonfinite:  # s3d: the step was not applied; stop, the final exam scores the weights before it
            write(dict(kind="nonfinite", step=it + 1, loss=loss_sum, grad_norm=gn))
            break
        if (args.tripwire5 and it + 1 == 5 and row.get("changed") is not None  # Wave 2d: a frozen start (a step
                and row["changed"] < args.tripwire5):                            # with no update logs None)
            tripped = True
            write(dict(kind="tripwire", step=5, changed=row.get("changed"), below=args.tripwire5))
            break
        if args.time_limit and time.time() - t_start > 60 * args.time_limit:
            break
        if not args.no_eval and args.eval_every and (it + 1) % args.eval_every == 0 and it + 1 < args.steps:
            e = dict(step=it + 1, **evaluate(gen, tok, test_prompts, test, args.eval_max_new_tokens))
            evals.append(e)
            write(dict(e, kind="eval"))
        if sd_path and ((it + 1) % args.ckpt_every == 0 or it + 1 == args.steps):
            write(dict(kind="state_saved", step=it + 1, save_s=state_save(it + 1, rows, evals)))
        if args.crash_after and it + 1 == args.crash_after:
            print(f"CRASH-AFTER {it + 1} (check)", flush=True)
            log.close()
            os._exit(17)

    if packed:
        pass  # packed codes are on the grid by construction
    elif args.arm in ("ticker", "copy4") and args.scales == "fp8":
        assert all(on_grid_s(p, mopt.state[p]["scale"]) for p in mats), "a matrix left the 4-bit grid"
    elif args.arm in ("ticker", "copy4"):
        assert all(on_grid(p) for p in mats), "a matrix left the 4-bit grid"
    if args.arm == "lora4":
        assert all(on_grid(m.weight) for m in lora_mods), "a frozen matrix left the 4-bit grid"
    if not args.no_eval and args.steps and not tripped:
        e = dict(step=len(rows), **evaluate(gen, tok, test_prompts, test, args.eval_max_new_tokens))
        evals.append(e)
        write(dict(e, kind="eval"))
    lora_rounded = None
    if args.arm == "lora4" and not args.no_eval and args.steps:
        # LoRA as a pure 4-bit model: merge the add-on into the 4-bit weights, round to nearest on the same grid (block
        # scales recomputed, as the ticker does) and take the exam again
        changed, total, d_sq, rel_sum = 0, 0, 0.0, 0.0
        rounded = []
        with torch.no_grad():
            for m in lora_mods:
                w4, merged = m.weight, merged_lora(m)
                r = quantize_rtn(merged)
                s = block_scale(w4)
                up, dn = side_gaps(w4.view(w4.size(0), -1, BLOCK) / s)
                gap = ((up + dn) / 2 * s).view_as(w4)
                d = merged - w4
                codes = lambda w: (2 * w.view(w.size(0), -1, BLOCK) / block_scale(w)).round()  # noqa: E731
                changed += (codes(r) != codes(w4)).sum().item()
                total += w4.numel()
                d_sq += d.square().sum().item()
                rel_sum += (d.abs() / gap).sum().item()
                rounded.append((m, r))
        if vgen is not None:
            vgen.load([(ckpt_name(names[m.weight]), r.to(adt)) for m, r in rounded])
            e = evaluate(gen, tok, test_prompts, test, args.eval_max_new_tokens)
            vgen.load(synced())
        else:  # the trainer generates: swap the rounded weights in with the add-on off, then put both back
            saved = [(m, m.weight.data.clone(), m.lora_scale) for m, _ in rounded]
            for m, r in rounded:
                m.weight.data.copy_(r)
                m.lora_scale = 0.0
            e = evaluate(gen, tok, test_prompts, test, args.eval_max_new_tokens)
            for m, w, sc in saved:
                m.weight.data.copy_(w)
                m.lora_scale = sc
        lora_rounded = dict(e, changed=round(changed / total, 6), addon_rms=math.sqrt(d_sq / total),
                            addon_over_gap=round(rel_sum / total, 6))
        write(dict(lora_rounded, kind="eval_lora_rounded"))
    timed = [r for r in (rows[1:] if len(rows) > 1 else rows) if not r.get("profiled")]  # step 1: warm-up; s3b:
    # a profiled step is not timed
    mean = lambda k: round(sum(r[k] for r in timed) / len(timed), 2) if timed else None  # noqa: E731
    summary = dict(header, on_grid=args.arm in ("ticker", "lora4", "copy4"), wall_s=round(time.time() - t_start, 1),
                   steps_done=len(rows), step_s=mean("step_s"), gen_s=mean("gen_s"), train_s=mean("train_s"),
                   opt_sync_s=mean("opt_sync_s"),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device == "cuda" else None,
                   acc_start=evals[0]["acc"] if evals else None, acc_end=evals[-1]["acc"] if evals else None,
                   lora_rounded=lora_rounded,
                   carry_violations=sum(r.get("carry_violations") or 0 for r in rows) if args.arm == "ticker" else None,
                   fp8_floored_max=max((r.get("fp8_floored") or 0 for r in rows), default=None),
                   changed_mean=(sum(r["changed"] for r in rows if r["changed"] is not None) /
                                 max(1, sum(r["changed"] is not None for r in rows))) if four else None,
                   evals=evals, train=rows, tripwire5=args.tripwire5 or None, tripped=tripped,
                   stopped_nonfinite=nonfinite, resumes=resumes or None,
                   fused_g_equal=mopt.fused_g_equal() if packed else None,
                   refresh_s=mean("refresh_s") if timed and timed[0].get("refresh_s") is not None else None,
                   train_tokens=mean("train_tokens"),
                   spec_accept_len=(sum(r["spec_accepted"] for r in rows if r.get("spec_drafts")) /
                                    max(1, sum(r["spec_drafts"] for r in rows if r.get("spec_drafts"))) + 1)
                   if any(r.get("spec_drafts") for r in rows) else None,
                   refresh_mode=vgen.info.get("refresh_mode") if args.gen == "vllm4" else None,
                   full_reload_error=vgen.info.get("full_reload_error") if args.gen == "vllm4" else None)
    if packed:  # measured again after training, once the momentum exists
        held, held_n = mopt.held_bytes()
        summary["state_bytes_held_end"] = round(held / held_n, 5)
    json.dump(summary, open(stem + ".json", "w"))
    if args.save:
        if packed:
            byname = dict(model.named_parameters())
            torch.save({n: (pl[n].dense() if n in pl else byname[n].detach()).cpu() for n in orig_order
                        if n in pl or byname[n].requires_grad}, stem + ".pt")
        else:
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, stem + ".pt")
    print(f"done: acc {summary['acc_start']} -> {summary['acc_end']}, {summary['step_s']} s/step, "
          f"{summary['wall_s']} s total", flush=True)
    if tripped:
        print(f"TRIPWIRE: share changed at step 5 below {args.tripwire5}; stopped", flush=True)
        sys.exit(4)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001  s3c: record running out of memory (memory runs), re-raise anything else
        msg = f"{type(e).__name__}: {e}"
        low = msg.lower()
        if isinstance(e, torch.OutOfMemoryError) or "out of memory" in low or "available memory" in low \
                or "kv cache" in low or "cuda error: out" in low:
            import traceback
            rec = dict(oom=True, stage=STAGE["now"], error=msg[:3000], traceback=traceback.format_exc()[-4000:],
                       argv=sys.argv[1:],
                       max_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None,
                       alloc_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None,
                       reserved_gb=round(torch.cuda.memory_reserved() / 2 ** 30, 2) if torch.cuda.is_available() else None,
                       device_free_gb=round(torch.cuda.mem_get_info()[0] / 2 ** 30, 2) if torch.cuda.is_available() else None)
            if STAGE["oom_path"]:
                json.dump(rec, open(STAGE["oom_path"], "w"), indent=1)
            print("OOM", json.dumps({k: v for k, v in rec.items() if k != "traceback"}), flush=True)
            sys.exit(3)
        raise
