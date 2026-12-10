# s3_rl.py CPU check (2026-12-07): the memory-real version trains bit for bit like s2h_rl.py — PASS, 26 of 26

**Question.** `s3_rl.py` stores the 4-bit arms the way the method says: two 4-bit codes per byte, FP8 block scales,
an int8 carry, int8 momentum. `s2h_rl.py` (Wave 2d) held all of this as fp32 numbers. Does the new storage change
training at all?

**Test.** Same start, same seed, 3 RL steps, on this machine's CPU (no GPU noise, so runs repeat exactly). After every
step, SHA-256 hashes of the weights, the carry, the momentum and the master copy. At the end, the saved weights are
compared bit by bit. Three versions of each run:
- `s2h_rl.py`: the Wave 2d script, unchanged.
- `s3_rl.py --storage fp32`: the new script with the old fp32 storage.
- `s3_rl.py` (packed): the new storage.

**Model.** A tiny random Qwen3.5 with the real architecture and tokenizer: 4 layers, hidden size 128. It has
707,584 weights in the decoder matrices and 32.5 M in all, most of them in the embedding. Built by `mk_tiny.py`.
Rewards are random (`--fake-reward`), so every step trains on something. Muon at learning rate 4e-5. 2 questions × 2
answers, 16 new tokens.

**Starts.**
- Round to nearest (P5, Wave 2d's e2d).
- A GPTQ-like start file (`mk_start.py`): the 4-bit value is the nearest value, and the "corrected" value is the
  weight plus noise of 0.3 of a block scale. Some leftovers then exceed half a gap, so `--leftover trim` has work to
  do.

## Result

| arm | start | s2h vs s3 fp32 (weights file, step numbers) | s3 fp32 vs packed (4 hashes × 3 steps, weights file) | s2h vs packed (weights file, step numbers) |
|---|---|---|---|---|
| ticker | round to nearest | same, same | same, same | same, same |
| ticker | GPTQ-like | same, same | same, same | same, same |
| copy4 (fp32 master) | round to nearest | same, same | same, same | same, same |
| copy4 (fp32 master) | GPTQ-like | same, same | same, same | same, same |
| float (16-bit RL) | 16-bit | same, same | — | — |

- "Weights file": all 55 saved tensors (32,498,488 values) compared bit for bit.
- "Step numbers": loss, gradient size, share of 4-bit values changed, update size and reward, every step.
- Share of 4-bit values changed per step (ticker, round-to-nearest start): 0.40%, 0.24%, 0.21%. So training moved
  the weights, and the checks compare runs that really did something.
- Details: `compare.json`, `runs_summary.json`. Command lines: `runs.txt`.

**One exception, and why it does not matter.** About 24,000 weights (0.07%) are 0 in both versions, but stored as −0
in the fp32 version and +0 in the packed one. The packed codes have only one zero. +0 and −0 multiply the same, and
the carry, the momentum, every later step and every other weight agree bit for bit. So the hash and the file check
treat −0 as +0, and the count is reported (`+0/-0 only` in `compare.json`). The first run of the check, before this
fold, showed the weight hash differing while the carry, momentum and master hashes matched. That is how it was found.

## Memory held, measured from the tensors (bytes per decoder-matrix weight, after 3 steps)

| arm | weights + optimizer state | gradient buffer (fp32) | total |
|---|---|---|---|
| ticker, packed | 2.594 (counted in Wave 2d: 2.594) | 4 | 6.59 |
| copy4, packed weights + fp32 master and momentum | 8.563 | 4 | 12.56 |
| float (fp32 weights and momentum, s2h's storage) | 8 | 4 | 12 |

Before s3, the ticker's 2.6 bytes were counted, not held: s2h kept fp32 copies, and Wave 2d's measured peaks were
nearly equal (29.9 GB ticker, 31.3 GB master copy). In s3 they are held. The gradient buffer is kept in fp32 so the
runs stay bit-for-bit equal to s2h. It is now the largest part of the ticker's memory.

## Not tested here

- GPU peak memory and speed. The CPU has no peak-memory counter for these runs; that needs a GPU run.
- vLLM generation with streamed weights (`--gen vllm`). The CPU runs use Hugging Face generation.
- The `--task math` path trains: on the tiny random model every MATH reward was 0, so no step trained. The data
  loads (7,498 training problems, MATH-500's 500), and the answer checker marks all 500 MATH-500 reference solutions
  correct against their official answers.
- Bit-for-bit equality on a GPU. GPU runs do not repeat bit for bit even with the same script (Wave 2b).
