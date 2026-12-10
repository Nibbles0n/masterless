# Writing the masterless paper: a guide for a first paper

You write the prose. Claude makes the figures and tables, checks every number, and reviews each section like a
reviewer would. This file is the plan for doing that in six weeks.

## 1. The deadline, worked backwards

ICML 2027 (Rio, July–August 2027). Deadlines are Anywhere on Earth, which is about 7 a.m. the next day in Eastern time.

| date | you | Claude / runs |
|---|---|---|
| **Dec 2–5** | Section 3 (Method) and Section 4 (Why EF fails with Muon) | Wave 1 finishes; final carry and format known |
| Dec 6–14 | Section 2 (Related work); Results 5.1–5.2 as the numbers land | Wave 2 (RL) runs; teaser figure, main table |
| **Dec 20** | | **Experiments frozen.** All final figures and tables done |
| Dec 20–31 | Results 5.3–5.4, Discussion, Limitations, Future work, Conclusion, then Introduction, then Abstract | Number check and reviewer-style notes on each section as you finish it |
| **Dec 31** | **Full first draft** | |
| Jan 1–7 | Outside readers (Algoverse mentor, Luis); fix what they find | Anonymised code repository; appendix assembled |
| **Jan 14** | **Abstract and title submitted** on OpenReview | |
| Jan 15–21 | Polish; page count; final read aloud | Final number check, reference check, blind-review check |
| **Jan 21** | **Submit** (one day before the Jan 22 deadline) | |

The holidays fall in the middle. If you lose days there, the thing to cut is polish, not the outside read.

## 2. The story in one sentence

> A QAT method for Muon: the trained weights *are* the 4-bit model, with the master copy folded into them as a small
> integer carry in each weight's own grid units. Putting the error into the momentum instead (ECO) breaks under Muon's
> orthogonalisation. Judged as 4-bit models, the ticker matches QAT through a full-precision master copy and beats
> training in 16 bits and rounding afterwards, at about a third of the master copy's memory, including in
> full-parameter RL.

Positioning (owner, 2026-12-04): this is a **QAT method**, and every comparison is of the final 4-bit model. That the
weight plus carry is mathematically a master copy is part of the design, not a weakness to hide: say it in the Method
section. Memory is a benefit, not the headline.

Every section should serve this sentence. If a paragraph doesn't help a reviewer see *why the method works* or *how
good the results are*, it goes to the appendix.

## 3. The order to write in (not the order of the paper)

1. **Method (Section 3)**, because you know it best and it barely changes.
2. **Why EF fails with Muon (Section 4)**, the heart of the paper. It doesn't change.
3. **Related work (Section 2)**: it doesn't depend on results.
4. **Results (Section 5)**, one subsection at a time as the numbers are final.
5. **Discussion, Limitations, Future work, Conclusion.**
6. **Introduction**: written last but one, because it promises what the paper delivers.
7. **Abstract**: last. It is a compressed introduction.

## 4. How to set it up

**Overleaf (recommended).**
1. Zip the folder `paper/icml/`.
2. In Overleaf, choose New Project → Upload Project.
3. Main document: `main.tex`. Compiler: pdfLaTeX.

Each section is its own file in `sections/`, so you can work on one at a time. When you finish a section, download it
back into the repo (or paste it to Claude) so it can be checked against the run files.

**The grey PLAN boxes** say what each paragraph should do and where its numbers come from. Write the paragraph, then
delete its box. To see the real length of the paper, uncomment `\plansfalse` in `main.tex`. Red **[...]** marks a
number we do not have yet. Dashed boxes are figures and tables Claude will make, drawn at about their final size.

**The old draft** (`paper/main.tex`, compiled as `paper/main.pdf`) has good maths, tables and explanations. Each
section file says which of its lines to look at. Reuse the content; write the sentences fresh in your own voice.

## 5. How each section works

**Introduction (1 page): four paragraphs and a list.**
1. The problem.
2. Why existing fixes fail.
3. Our idea.
4. What we found.

Then 3 contribution bullets. The reader should know the whole paper after page 1. A reviewer decides "accept-ish" or
"reject-ish" by the end of the introduction and then reads the rest looking for reasons.

**Related work (0.75 page): grouped, not listed.**
- Four groups, each a paragraph with a bold title.
- Each group ends with how *this* paper differs.
- Be generous to the closest work (Error Diffusion, ECO). Reviewers are often those authors.

**Method (1.5 pages): enough to re-implement.**
- Equations first, then one sentence per design choice saying *why*.
- Evidence for the choices goes to Results or the Appendix, not here.

**Mechanism (1 page): claim, maths, measurement.**
- Say in words what Proposition 1 means before and after it. Most readers skip the symbols.

**Results (2.5 pages): one question per subsection.**
- Open each subsection with the question.
- Answer it in the first sentence with the number.
- Then the evidence (table or figure).
- Then the caveat.

**Discussion / Limitations / Future work / Conclusion (1 page together).**
- Discussion is ideas, not new numbers.
- Limitations are specific ("largest model 0.8B"), not generic ("more work is needed").

## 6. Rules that make a paper read well

- **Topic sentence first.** The first sentence of each paragraph says its point; the rest supports it. A reader
  skimming first sentences only should get the paper.
- **Every figure and table answers one question, and its caption states the answer.** "Final loss of each method" is
  a label. "The ticker matches the float copy at a third of the memory" is a caption.
- **Every number comes from a `RESULT.md` file.** Use the same number of decimals for the same quantity everywhere.
  Always give ± with what it is (standard error over seeds, or paired over windows).
- **Each number appears in full once**, in the results. Elsewhere, say it in words ("within a thousandth of a nat").
- **Name things once and keep the name.** "The ticker", "the float copy", "bf16-SR". Never "ours" as a noun.
- **Present tense for facts and the method, past tense for what you ran.** "Muon orthogonalises its momentum."
  "We trained GPT-2 small for 100M tokens."
- **Say the failures plainly**, without announcing honesty. "The criterion was not met: the ticker ends 3.7 points
  behind." Not "we honestly report...".
- **Read every paragraph aloud.** If you wouldn't say it that way to a colleague, rewrite it.
- See `paper/WRITING_CHECK.md` for the habits that made the old draft read as machine-written.

## 7. ICML specifics

- **8 pages** for sections 1–6 (abstract through conclusion). References, the impact statement and the appendix are
  unlimited. Figures and tables count towards the 8.
- **Double-blind.** The submitted PDF has no name and no GitHub link. The style hides the author block by itself.
  Point to code with an anonymised link (for example anonymous.4open.science). Don't write "in our previous work".
  Posting to arXiv during review is allowed.
- **Impact statement** after the conclusion (required in 2026; check the 2027 call when it is posted).
- Style files: the ICML 2026 ones are in this folder; replace `icml2026.sty`/`.bst` when the 2027 files are out.
- **What reviewers check first:** is the idea new, are the baselines the strongest reasonable ones, are there error
  bars, is it big enough to matter, is it clearly written. Waves 1–2 exist to answer the baseline questions.

## 8. How we work together (Overleaf free plan, no Git)

**Who owns which files.** Nobody edits the other's files, so nothing ever clashes.

| files | owner | how they change |
|---|---|---|
| `sections/*.tex` | you, in Overleaf | you write |
| `figures/*`, `tables/*.tex` | Claude, in the repo | made by script from the run files; never edited by hand |
| `main.tex`, `refs.bib` | either | say "I'm changing main.tex" first |

Your text pulls Claude's files in: `\includegraphics{figures/...}` and `\input{tables/...}`. When a number changes,
Claude regenerates the file, and your sentence about it is flagged for you to update.

**Claude → you (figures and tables).** Claude sends `figures-pack.zip` (made with `python paper/icml/sync.py pack`).
In Overleaf, open the `figures` and `tables` folders and upload the pack's files over the old ones.

**You → Claude (a check).**
1. In Overleaf, open Menu → Download → Source.
2. Attach that zip in the chat and say which section to check.
3. Claude runs `python paper/icml/sync.py receive <zip>`. This copies in only `sections/`, `main.tex` and `refs.bib`,
   and shows what changed since the last round.
4. Claude replies with a list, never a rewrite:
   - every number checked against the run files;
   - sentences that are unclear or claim more than the data shows;
   - what a reviewer would attack;
   - missing citations.
5. When you ask, Claude commits that round to the repo, so every version of the paper is backed up in git.

For a quick look at one paragraph, just paste it into the chat.

**Figures:** tell Claude what question a figure should answer. Claude makes it from the run files, at the right size
for a two-column page, and sends a new pack.
