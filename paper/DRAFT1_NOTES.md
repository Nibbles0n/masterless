# Notes on draft 1 (PDF of 2026-12-20)

Line numbers are the grey numbers in the PDF margin. Each item says what to change and why. I have not touched the
.tex files.

**Overall:** the draft is in good shape. The story is clear, the 4B shortfall is stated, and the proof is correct
(checked line by line). Almost every number matches the run files. Most of what is left is the five fixes below. The
main text ends on page 7, so there is one page to spare under ICML's 8.

---

## A. Fix before anything else

**1. The Overleaf figures and tables are an old pack.** Upload `paper/icml/out/figures-pack.zip` (sent yesterday).
The PDF has:
- an old Figure 1 with no 4- and 6-bit carry line;
- Table 1 mixing formats: ECO-Muon 1.78, Kahan 5.78 and ECO-AdamW 8.75 are first-format bytes next to the ticker's
  2.59. Replace it with `\input{tables/tab_bytes}`, which is all in the final format and has the RL column;
- Table 2 with no carry rows and no frozen control row;
- Table 3 with 23 of the 41 criteria lines. **None of the 4B lines is in it**, so the table hides the 4B failure that
  the text admits. The new one has all 41 lines.

**2. The "mismatch / off-policy" argument does not apply to the fp32 copy.**
(Abstract 013–016; intro 020–026; 5.3 269–273.) With a master copy, the forward pass and the RL answers use the
rounded 4-bit weights, so that method is on-policy too. Our fp32-copy RL arm generated with its 4-bit weights. The
mismatch argument holds only against training in 16 bits and rounding afterwards: 16-bit RL then GPTQ, bf16 training,
and LoRA. Against the fp32 copy, the ticker's advantage is memory, nothing else. A reviewer will catch this in the
first paragraph. Suggested framing: "a master copy costs memory; training in 16 bits and rounding afterwards costs a
train/serve mismatch; the ticker avoids both."

**3. Most of the +7.86 lead over standard QAT comes from the start, not from the ticker** (intro 063–064, 5.3).
Standard QAT started from round to nearest (46.32%), while the ticker started from GPTQ (51.71%). The fp32 copy from
the same GPTQ start also beats standard QAT, by +6.17 ± 2.34 [runs/s2/W2d/RESULT.md]. Honest wording: "starting from
GPTQ is worth about 6 points, and the ticker keeps GPTQ's leftover in its carry." Alternatively, drop standard QAT from
the intro.

**4. "Outperforms 16-bit training rounded with GPTQ" (abstract 031) fails the paper's own rule.**
- Those rows (+0.0091, +0.0122) are single runs. Appendix B (518–520) says a single-run difference counts only if it
  is over 10× the largest seed spread in the table. In Table 2 that threshold is about 0.033.
- Table 3 already marks the GPTQ line "not met".
- Fix: drop it from the abstract, or write "in single runs".

**5. The 4B paragraph and the conclusion.**
- "These results are close because the measurements are fairly noisy, and the real win is…" (316–319) reads as an
  excuse. The pass line (W3g-A) was not met; say that plainly, then give the memory result.
- The fp32 copy did not fail to run. It ran by moving about 58 GB into main memory, at a similar step time (53–69 s
  against the ticker's 51–60 s). So "where the fp32 copy runs out of memory" (abstract 037–038, conclusion 366–367)
  should be "where the fp32 copy has to move about 58 GB to main memory".
- The conclusion (362–367) leaves out the 4B shortfall. Add half a sentence.

## B. Fix, smaller

6. **Two methods have nearly the same name.** "bf16-SR" means training in bf16 and rounding afterwards. "bf16 copy,
   random rounding" means a 4-bit forward pass with a bf16 master copy. Both use 3.03 bytes.
   - Section 4.4 (219–221) says "bf16-SR is close in both performance and memory". That is true of the bf16 copy
     (+0.0031). bf16-SR is +0.0463 after rounding to nearest and +0.0122 after GPTQ.
   - Suggest "bf16 training" against "bf16 copy" throughout, including Table 7 and Section 6 (287–288).
7. **0.8B RL peak memory, 29.89 vs 31.28 GB (218–219), is only 4% lower.** Used here, it undercuts the 3× claim.
   - My guess at the reason: at 0.8B, vLLM's reserved memory and the activations dominate, not the training state.
     I have not checked this.
   - I'd drop the two GB figures from 4.4 and point to Appendix F (0.32× the standard setup, measured cleanly).
8. **"Tied or slightly ahead" (307–308)** → "tied". The "above 0" line (W2d-A+) was not met.
9. **Appendix I:** add that the GPTQ-start 4B runs (W3g) were planned after the round-to-nearest 4B runs fell short.
   It is true, and saying it first is far better than a reviewer finding it.
10. **Appendix D (594–597) uses cross-format numbers** (+0.0207, +0.0083, +0.0028 against the first-format float
    copy). The same-format numbers exist. Against the fp32 copy: 4-bit +0.0188, 6-bit +0.0066, 8-bit +0.0010.
    Against the ticker: +0.0178 ± 0.0001 and +0.0055 ± 0.0006.
11. **Hysteresis is used (5.4, Appendix D) but never defined.** One sentence in Section 4 is enough: "a weight ticks
    only once its target is a set fraction of a gap past the rounding line".
12. **A result worth one sentence in 5.4:** the 4-bit carry beats the FP8 copy at the same 2.09 bytes, by 0.025. The
    6-bit carry does *not* beat the bf16 copy (+0.0025). Saying the second one makes the first more believable.

## C. Numbers

| line | draft says | should say | source |
|---|---|---|---|
| ~150 | FP8 scales cost "about 0.001 nats" | about 0.0015 (ticker 3.2888→3.2903, fp32 copy 3.2875→3.2891) | Table 2 |
| 052–058 | ECO +0.0210 / +0.0320 next to "2.59 bytes" | add "(first format, fp32 scales)" | Table 2 |
| 070–071 | from scratch "only slightly behind" | +0.0093 ± 0.0023, about 9× the continued-training gap | P2 |
| 135–137 | "the entire update arrives whole" | "the entire error arrives" | — |
| App. J | compute: stage 1 only (204 units) | add stage 2 Colab units and $64.35 on Vast for 4B; the Impact Statement promises the total | W3g RESULT |
| App. J | "all runs are deterministic given their seed" | true for GPT-2 (strict deterministic mode); not checked for RL with vLLM sampling. Narrow it to GPT-2 | plan |
| App. J, 5.3 | "a single 96 GB GPU" | name the card | — |

**Checked and correct:**
- abstract: 4.6%, 2.59 / 8.00, 0.0010 ± 0.0002, +1.69 ± 2.03, +1.31 ± 1.23, 1.47 ± 0.85;
- intro: 71.9 / 70.2, +7.9 ± 1.9, 2.20 ± 1.33;
- Section 3: cosine 0.65–0.77, 0.046 ± 0.002;
- 4.2: 1/254;
- 5.3: 71.92 ± 1.02, 48.1→47.7, 58 GB;
- 5.4: below 0.003; 12-bit prediction;
- Limitations: 13.5 vs 6.3 s;
- every row of Tables 2, 4–8;
- Appendix F: 0.318×, 0.87×, 0.91×; 2B at 8.34 GiB while the standard setup runs out of memory;
- Appendix G: 68.59 ± 0.58, +20.4 [+18.0, +22.9], LoRA 70.6 / 70.2 / 72.8, the 4B exam curve and step times;
- Appendix I: 41 lines, 17 not met.

## D. Missing citations
- MATH (Hendrycks et al., 2021) and the MATH-500 split (Lightman et al., 2023, "Let's Verify Step by Step").
- Qwen3.5 (model card or report).

## E. Wording (your voice; flag only)
- "On-policy" / "off-policy" are RL words. In 5.1 (pretraining, ~218 and 251) say "trained in the format it is served
  in" instead.
- Section 3: small errors are *enlarged* (7.6× at 1% of the momentum), not just shrunk. Panel (b) shows it, and a
  reader will ask. One clause: "Muon resizes the error to match the momentum, whatever its own size."
- These read informal or larger than the data: "more than sufficient", "extremely competitive", "This sounds
  obvious, but it is important", "dove into", "greatly improved" (give the number), and "the ticker is the method
  that works with Muon" (→ "a method").
- Section 6: "Our noise model failed because… bouncing" is a guess at the cause. Write "likely because".
