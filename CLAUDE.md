# Masterless working rules

A small PyTorch research repo: Muon without a full-precision weight copy, for low-bit training.
- **Current work: stage 2** (taking the paper to a main venue). Plan, pass lines and checklist: `STAGE2_PLAN.md`;
  results in `runs/s2/`. Work on the first unchecked wave only.
- History: `PLAN.md` (milestones 0–7, side studies) and `PAPER_PLAN.md` (the paper sprint P0–P6, results in
  `runs/paper/`). Do not edit their pass lines.

- **One file per step.** Copy the closest earlier script to a new file and change what the step needs; never edit a
  script whose runs are already reported. Keep files self-contained (one command runs them). No framework, no package.
- **Pass lines go into the plan before the run** and are never moved after seeing a number. A failed line is a result.
- **Compute:** this machine's CPU (6 cores: at most 3 runs at once, 2 threads each) for smoke tests only. GPU work on
  Google Colab through the `colab` CLI (T4, L4, G4, A100, H100; the account gets about 200 free units a month). Follow
  `~/.claude/COMPUTE.md`: long jobs through `colab-job`, every remote call under `timeout`, check
  `colab sessions` at the end of every turn. Compare methods only on the same GPU type and number format. Pipe colab
  output through `sed -E 's/token=[^ &]*/token=REDACTED/g'`; never print or commit any token. No Vast.ai or other paid
  machines unless the owner asks in the conversation.
- **Results:** `runs/**/*.json` and each step's `RESULT.md` are committed (numbers as mean ± standard error over seeds,
  pass or fail, what was not tested); checkpoints and `data/` are not.
- **Environment:** `~/.venvs/masterless/bin/python`.
- **Commit only when asked.**
- **Explain to the owner in plain words** (grade-12 maths, no unexplained acronyms).
- **The paper** (`paper/`): the owner writes the prose by hand. Figures and tables are made by script from the run
  JSONs; do not rewrite the owner's text unasked.
