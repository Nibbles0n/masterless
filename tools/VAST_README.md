# Vast.ai GPU server (`vast-gpu`) for masterless

`tools/vast_mcp.py` is a small server that lets Claude Code rent a GPU on Vast.ai, run one masterless job on it, bring
the results home and destroy the machine. It is a copy of the SwitchNet server (`~/switchnet/tools/vast_mcp.py`),
changed for masterless jobs. It is registered in `.mcp.json` as `vast-gpu` and loads when a new Claude Code session
starts in this folder (or after `/mcp` reconnect).

Vast bills by the second while a machine exists, busy or idle, and unlike Colab nothing on Vast's side stops an idle
machine. So the rule here is simple: **every job ends by destroying its machine**, and three separate things make sure
of it (see "Safety rules").

Renting costs money. Only the owner decides to spend it, and how much (`max_usd`).

## The tools

Read-only (cost nothing):

| Tool | What it does |
|---|---|
| `search_gpus` | Lists rentable single GPUs, cheapest first, per class: `A100_80`, `H100_80` (SXM or PCIe), `A100_40` (also `H100_NVL` on request). Default filters: host driver supports CUDA 13.0 or newer, reliability at least 0.98, verified host, disk at least 120 GB, download at least 1,000 Mbit/s, price at most $4/h, not in China (Hugging Face downloads fail there). Every filter is an argument. Prices include storage for the disk size. |
| `account_balance` | The account credit in dollars (only the money fields are returned). |
| `list_active_instances` | Every live machine on the account, with its price per hour and the total burn rate. Every task that used Vast ends with this showing count 0. |
| `poll_job` | Where a job is: phase, minutes, cost so far, the last lines of its log. When it has ended: exit code, where the outputs landed, whether the destroy was confirmed. |
| `diagnose_failure` | Reads a failed job's downloaded logs and names the likely cause (out of GPU memory, disk full, pip failure, Hugging Face download, cuDNN mismatch, driver fault, vLLM start-up, the job's own gate, Python error, time limit) with the next step. Also lifts the two-failure stop once (see below). |

Spend money or change a machine:

| Tool | What it does |
|---|---|
| `run_job` | The normal way to use a GPU: checks the job locally, rents, uploads, runs, downloads, destroys. Returns at once with a `job_id`. |
| `stop_job` | Ends a running job now: downloads what exists, destroys the machine, confirms. |
| `teardown_gpu_instance` | Destroys one machine by its contract id. Check the id against `list_active_instances` first. |
| `provision_gpu_instance` | Rents a machine and waits until it answers on SSH (or destroys it). Only for diagnosis; `run_job` rents by itself. |
| `run_ssh_command` | Runs one command on a machine, for probes and diagnosis only, never to run a job. |
| `sync_files` | rsync to or from a machine (the image has no rsync until you `apt-get install -y rsync`; `run_job` does not need it). Downloads must land under `runs/` or `logs/`. |

## Running a masterless job end to end

A job is the same kind of script as on Colab (`runs/s2/jobs/jobW2d.sh`): a bash script that installs the pinned
packages, runs `python s2h_rl.py ...` several times, writes logs and result JSONs, and packs them into a `.tar.gz`. The
server unpacks the code into `/content/ml` on the machine, the same folder as on Colab, so `cd /content/ml`,
`source /content/ml/runs/s2/jobs/...` and `tar czf /content/W2X.tar.gz ...` work unchanged.

1. **Write the job script and pre-register** its pass lines in `STAGE2_PLAN.md` as usual. Copy the Colab job and its
   `*_common.sh` to new files. Two Colab assumptions need a look:
   - the version gate (`w2b_versions.py`) checks the GPU name (`NVIDIA A100-SXM4-40GB`); a Vast GPU may be another
     model. Compare methods only on the same GPU type: run all arms of a comparison on one GPU class.
   - the budget file (`*_budget.sh`) is in Colab units; on Vast set `BUDGET_H` from the dollar cap
     (`max_usd / price per hour`, less about 50 minutes for start-up and download).
2. **Search:** `search_gpus()` (or `search_gpus(gpu_classes=["A100_80"])`). Pick an offer and one or two fallbacks.
   Offer ids change often (the same machine came back under a new id within minutes), so search right before step 3.
3. **Launch:**
   ```
   run_job(job_script="runs/s2/jobs/jobW2e.sh",
           files=["s2h_rl.py", "s2_rl.py", "s2g_gptq_qwen.py", "runs/s2/jobs/w2e_common.sh",
                  "runs/s2/jobs/w2e_budget.sh", "runs/s2/jobs/w2b_versions.py", "runs/s2/jobs/w2e_gate.py"],
           remote_outputs=["/content/W2E.tar.gz"],
           offer_id=<id>, fallback_offer_ids=[<id2>],
           max_hours=4, max_usd=6, local_dir="s2/W2e_vast")
   ```
   Before anything is rented, the preflight checks: the job script exists and `bash -n` passes; every listed file
   exists inside the repo and is not a credential file; every Python file compiles (`py_compile`, masterless venv);
   every `*.py` / `*.sh` the job's shell files name is in `files`; the upload is under 500 MB; `local_dir` is under
   `runs/` and empty (reported results are never overwritten). It also refuses if `max_usd` cannot pay for
   `max_hours` plus 50 minutes of margins at the offer's price.
4. **Background work** (no need to watch it):
   rent (image pull, SSH check; a failed boot destroys the machine and tries the fallback offer) → a check that the GPU
   is there and torch sees CUDA → upload a tar of `files` → start `bash job_script` detached, under
   `timeout max_hours`. A separate local process, the *finisher*, then checks every minute for the job's exit-code
   file. When it appears, the finisher downloads `remote_outputs` and the job's own log into `runs/<local_dir>/`
   (`*.pt` skipped), destroys the machine, checks the account listing until it is gone, and writes
   `runs/<local_dir>/vast_job.json` (GPU, price, hours, estimated cost, exit code, what was downloaded).
5. **Poll** with `poll_job(job_id)` every few minutes if you want progress; nothing depends on it.
6. **End of turn:** `list_active_instances` must show count 0 and burn rate 0. Unpack the tarball, write `RESULT.md`.

Where things are kept: event log `logs/vast/provision.log` (every rent, state change, destroy), watchdog log
`logs/vast/watchdog.log`, the finisher's log `logs/vast/finisher_<job>.log`, command logs `logs/vast/remote_*.log`,
upload bundles `logs/vast/bundles/` (`logs/` is gitignored). Job records and the failure counts live in
`~/.local/state/masterless-vast/`; the live machine, if any, in `~/.config/masterless/active_instance.json`.

## Safety rules

- **The machine always ends.** Three independent stops:
  1. the **finisher** (a local process of its own, still running if Claude Code or the server exits) destroys the
     machine when the exit-code file appears, at the deadline, after 20 minutes without SSH while the job runs, if
     the job was never launched within 40 minutes of the machine being ready, or if Vast lists the machine as dead;
  2. the **watchdog** (also a local process of its own, armed at rent time) destroys the machine when its lifetime
     is up, no matter what;
  3. **on the machine**, the job runner destroys the machine itself 20 to 30 minutes after the job ended if nobody
     else has (enough time for the finisher to download), and a timer started with the job destroys it 5 minutes after
     the lifetime is up. This is the stop that works even if this computer is off.
  The lifetime is the smaller of `max_hours` + 50 minutes and what `max_usd` buys at the machine's price.
- **Dollar cap:** `max_usd` (default $5) per job. The job itself is killed at `max_hours` (exit code 124), leaving
  20 minutes to download before the lifetime ends.
- **Boot caps:** image pull at most 15 minutes (`VAST_MCP_BOOT_MAX_S`), then SSH must answer within 3 minutes of
  Vast saying "running" (`VAST_MCP_SSH_READY_TIMEOUT_S`), then an SSH login must work. Readiness is read from Vast's
  `actual_status`, never `cur_state`. A dead container or a fatal Docker message (bad image, full disk) is destroyed
  at once. A create reply without `success: true` is destroyed at once.
- **Two-failure rule:** after two failures in a row of the same job script, `run_job` refuses. After two failed
  rent attempts in a row (each may try several offers), renting refuses. Then: run `diagnose_failure` (lifts the stop
  for one relaunch), change one thing, or ask the owner about `force=True`.
- **Secrets:** the Vast key stays in `~/.config/vastai/vast_api_key` and is read only by the `vastai` program; it is
  never uploaded. Every log line and tool result is passed through a filter that masks key=value secrets, Bearer
  headers, Hugging Face tokens and the account key itself. Files named like `.env`, `*token*`, `*secret*`,
  `*api_key*`, `id_rsa*` are refused by the preflight (code files `.py`/`.sh`/`.md` excepted).
- **Downloads are untrusted:** they are unpacked with Python's safe "data" filter (no absolute paths, no links out).
- **Never:** run a job with `run_ssh_command`; leave a machine up at the end of a turn; pass `force=True` without the
  owner saying so in the conversation; rent without the owner's go-ahead and cap.

## The image, and why

`pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime` (checked on Docker Hub, 2026-12-07: exists, pushed 2026-07-08,
3.0 GB compressed). Reasons:

- it already holds torch 2.13.0 built for CUDA 13.0, the version the masterless jobs pin, so the job's
  `pip install torch==2.13.0 vllm==0.32.0 transformers==5.19.0 flash-linear-attention==0.6.0 fla-core==0.6.0` only
  adds vLLM, transformers and fla on top, as on Colab;
- Ubuntu 24.04 with system Python 3.12, the same Python as Colab, so the same wheels install;
- it is small. SwitchNet's boot failures were mostly slow image pulls on cold hosts; the `-devel` variant is 12 GB.
  vLLM, flashinfer and Triton bring their own compiler pieces as pip wheels (Colab's list has `nvidia-cuda-nvcc`),
  so the runtime image should be enough. If a job needs the full CUDA toolkit, pass
  `image="pytorch/pytorch:2.13.0-cuda13.0-cudnn9-devel"` and expect a longer boot.
- That Python refuses plain `pip install` as root (Ubuntu's "externally managed" rule), so the job runner sets
  `PIP_BREAK_SYSTEM_PACKAGES=1`.

A plain `nvidia/cuda:13.0-runtime` image plus pip would also work but must download torch (about 3 GB) on every
machine, at the host's download price.

## Lessons from SwitchNet (docs, spend log, provision log)

- **Most failures were the host, not the code.** On 2026-10-03, 8 rent attempts on 8 different offers failed in one
  evening: 4 times the create call answered `success: false` (a contract id was still made, and was destroyed), once
  the container's SSH never accepted the key, twice the container never started listening. On 2026-10-13 and 10-16,
  six of eight attempts timed out with Vast saying "running" while SSH stayed unreachable for 3 minutes. The two
  successful boots took 25 s and 196 s. So: always give fallback offers, expect a few cents lost per failed boot, and
  stop after repeated failures (that is what the two-failure rule is for) instead of retrying blind.
- **A client timeout during renting does not mean nothing was rented.** Read `logs/vast/provision.log` before trying
  again; a retry rents a second machine.
- **Detach the job with `setsid`.** With plain `nohup`, the job runner died when the SSH session closed, 3 times out of
  3, and the job looked "running" forever.
- **Check which machine you destroy.** A SwitchNet worker once destroyed a healthy machine, mistaking it for a dead
  one from an old note. Compare contract ids with `list_active_instances` first.
- **Results were lost by transfer bugs** (swapped rsync arguments; results folder excluded from the upload). Here the
  download is tested offline, and every job writes `vast_job.json` listing what was and was not downloaded.
- **Multi-line commands were mangled** by an early runner. Here the job is a script file, never a command string.
- **SwitchNet's reliability filter never worked:** `vastai` 1.7.0 ignores `reliability2` in a search query
  ("Unrecognized field") and returns unreliable hosts too. This server filters on `reliability` and re-checks the
  number on every offer. Likewise an `id=` search returns nothing; offers are looked up by their machine instead.
- Cost scale for reference: SwitchNet's runs were RTX 3090 / A4000 at $0.09-0.18/h. An A100 80GB is about $1/h
  and an H100 about $2.3-4/h, so a 3-hour job is $3-12: set `max_usd` deliberately.

## Not verified yet

(Updated 2026-12-08. W3m rented one A100 with this server: rent → setup check → upload → run → download → destroy
confirmed worked, $0.05, boot to launch 2.6 minutes; its job failed inside on pip (`runs/s3/W3m_vast/`). Wave 3's
environment avoids that failure with its own virtual environment.)

- The on-machine self-destroy reads `CONTAINER_ID` and `CONTAINER_API_KEY` (the per-machine key Vast puts into the
  container) and calls Vast's API (`DELETE /instances/<id>/`, falling back to stop). Whether that key may destroy (and
  not only stop) its own machine is not tested. The finisher and the watchdog do not depend on it.
- The rent → upload → run → download → destroy path has run once for real (W3m, a job of one minute); a job of
  several hours, the 10-minute mirror and several machines at once have not.
- Whether the image's torch reports `2.13.0+cu130` (what `w2b_versions.py` expects) or plain `2.13.0`.
- How long the image pull takes on Vast hosts (3 GB; SwitchNet's 4 GB image took 25-196 s when boots worked).

## Wave 3 fleet (`tools/w3_fleet.py`)

Many runs on one GPU variant under one dollar cap, on top of `run_job` (2026-12-08). The Vast path itself was proven
once by W3m (A100, `runs/s3/W3m_vast/`); GPU classes `RTX_PRO_6000_S` and `RTX_PRO_6000_WS` were added for Wave 3.

```bash
export VAST_AI_BIN=/home/ubuntu/base/bin/vastai
/home/ubuntu/base/bin/python3 tools/w3_fleet.py plan                      # read-only: offers, prices, credit
setsid nohup /home/ubuntu/base/bin/python3 tools/w3_fleet.py go --variant WS --fleet-usd 130 --yes-owner-approved \
    > logs/w3fleet/go.out 2>&1 < /dev/null &                                # only after the owner's yes
/home/ubuntu/base/bin/python3 tools/w3_fleet.py status                    # any time, no ssh
/home/ubuntu/base/bin/python3 tools/w3_fleet.py stop-all                  # ends launching and every live job
```

`go` runs the smoke test W3s, re-judges it here with `w3s_decide.py`, and only if every W3s line passes writes
`w3_settings.sh` and starts the 9 runs (3 at a time, seed by seed). The fleet process can be restarted with `runs`
(same flags): it adopts live jobs and ends jobs left booting by a dead fleet process. If the fleet process dies, the
runs still finish: each job's finisher downloads and destroys its machine, and each machine destroys itself at its
deadline. Only the 10-minute mirror (`runs/s3/W3_live/`) and relaunches stop. Dry run with a fake Vast:
`runs/s3/W3/check/fleet_dryrun.py`.
