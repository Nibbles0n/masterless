#!/usr/bin/env python3
"""MCP server (mcp 2.x MCPServer) for running masterless GPU jobs on Vast.ai.

Adapted from SwitchNet's tools/vast_mcp.py. Same safety machinery, masterless
job flow. Plain-words notes and the end-to-end recipe: tools/VAST_README.md.

Safety machinery (kept from SwitchNet):
- create responses with success != True are destroyed at once (a contract id
  can exist while the instance never deploys);
- boot readiness reads Vast's actual_status, never cur_state (that one reads
  "running" from the first second). The image pull is capped by the boot
  budget (VAST_MCP_BOOT_MAX_S, default 900 s); once the container runs, the
  SSH port has VAST_MCP_SSH_READY_TIMEOUT_S (default 180 s) to accept TCP,
  then an ssh login probe must pass. A dead container or a fatal docker
  message is destroyed at once, and every failure path destroys the contract;
- a boot-time watchdog is armed the moment a contract exists, replaced by a
  lifetime watchdog once ready: a detached OS process that destroys the
  contract when its time is up, even if this server or the agent session dies;
- fallback offers inside one provisioning call; secrets are redacted from
  every log line and tool result; teardown treats 404 as already destroyed;
- remote commands over direct SSH (never `vastai execute`), unbuffered, exit
  code carried in-band, early abort on fatal CUDA/driver patterns;
- the two-failure rule (here keyed on the job script), a provision event log
  (logs/vast/provision.log), list_active_instances with the burn rate.

Added for masterless (Vast has no idle reaper, see ~/.claude/COMPUTE.md):
- every job ends the machine. A detached local "finisher" process (started by
  run_job, independent of this server and of the agent) watches for the job's
  exit-code file, downloads the outputs into runs/, destroys the instance and
  confirms it is gone. On the instance, the job runner destroys the instance
  itself if nobody has done so within a grace window after the exit-code file
  appears, and a separate on-instance timer destroys it at the hard deadline;
- per-job dollar cap (max_usd, default $5) and max-hours limit: the instance
  lifetime is min(max_hours + margins, max_usd / price per hour); both the
  local watchdog and the finisher tear it down at that point;
- preflight: the job script exists and passes `bash -n`, every listed file
  exists inside the repo, every Python file compiles (`py_compile`).

Run:  python3 tools/vast_mcp.py              (stdio MCP server)
      python3 tools/vast_mcp.py --finish ID  (the finisher; started by run_job)
"""

import fcntl
import json
import os
import re
import selectors
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import paramiko

    _SSH_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
        paramiko.SSHException,
        OSError,
    )
except ImportError:
    paramiko = None
    _SSH_TRANSPORT_ERRORS = (OSError,)

from mcp.server import MCPServer

mcp = MCPServer("vast-gpu")

VAST_BIN = os.environ.get("VAST_AI_BIN") or shutil.which("vastai") or "vastai"
SSH_USER = os.environ.get("VAST_SSH_USER", "root")

# PyTorch's own image, CUDA 13.0 runtime with torch 2.13.0 already in it (the
# version the masterless jobs pin), Ubuntu 24.04, system Python 3.12 (as on
# Colab). 3.0 GB compressed, so it pulls fast; the job script pip-installs
# vllm/transformers/fla on top (see VAST_README.md).
DEFAULT_IMAGE = "pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime"
DEFAULT_TTL_MINUTES = 45
DEFAULT_MAX_USD = 5.0
DEFAULT_DISK_GB = 120
# Remote folder the code bundle is unpacked into. /content/ml is the Colab
# layout, so job scripts written for Colab (cd /content/ml, pack to
# /content/X.tar.gz) run unchanged.
DEFAULT_REMOTE_ROOT = "/content/ml"

# GPU classes for search_gpus: Vast gpu_name values (spaces as underscores in
# queries) and the VRAM range in GB that defines the class.
GPU_CLASSES: dict[str, dict[str, Any]] = {
    "A100_80": {"names": ["A100 SXM4", "A100 PCIE"], "vram": (70, 90)},
    "H100_80": {"names": ["H100 SXM", "H100 PCIE"], "vram": (70, 90)},
    "A100_40": {"names": ["A100 SXM4", "A100 PCIE"], "vram": (35, 45)},
    "H100_NVL": {"names": ["H100 NVL"], "vram": (90, 100)},
    # Wave 3 (2026-12-08): Blackwell RTX PRO 6000, 96 GB. Server and Workstation editions are listed apart on Vast
    # and are never mixed inside one comparison.
    "RTX_PRO_6000_S": {"names": ["RTX PRO 6000 S"], "vram": (90, 100)},
    "RTX_PRO_6000_WS": {"names": ["RTX PRO 6000 WS"], "vram": (90, 100)},
}
DEFAULT_GPU_CLASSES = ["A100_80", "H100_80", "A100_40"]

_CREATE_TIMEOUT_S = 120
_POLL_INTERVAL_S = 5


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# Total seconds from create to SSH-ready. Covers the image pull, the slow
# phase on a cold host. Override via VAST_MCP_BOOT_MAX_S.
_BOOT_MAX_S = _env_int("VAST_MCP_BOOT_MAX_S", 900)
# Seconds allowed AFTER Vast reports actual_status == "running" for the SSH
# port to accept TCP (proxy/sshd warm-up). Override via VAST_MCP_SSH_READY_TIMEOUT_S.
_SSH_READY_TIMEOUT_S = _env_int("VAST_MCP_SSH_READY_TIMEOUT_S", 180)
# The boot watchdog fires this many seconds after the boot cap, so the
# provisioning loop's own deadline always expires first.
_BOOT_WATCHDOG_MARGIN_S = 120
# Docker messages that will not clear by waiting. Matched case-insensitively
# as substrings of status_msg. Keep narrow: a transient message must never
# kill a healthy boot.
_FATAL_STATUS_MSG = (
    "pull access denied",
    "manifest unknown",
    "unable to find image",
    "no space left on device",
    "oci runtime create failed",
)
_SOCKET_PROBE_TIMEOUT_S = 3
# ssh-auth probe policy after TCP readiness: 6 attempts x 15s (~90s total).
_SSH_AUTH_PROBE_ATTEMPTS = 6
_SSH_AUTH_PROBE_DELAY_S = 15
_SSH_AUTH_PROBE_TIMEOUT_S = 20
_SSH_KEY_CANDIDATES = ("id_ed25519", "id_rsa")
_EXIT_CODE_MARKER = "EXIT_CODE:"
_CHUNK_BYTES = 65536
_DEFAULT_TAIL_LINES = 80

# Job-lifetime margins (seconds).
_SETUP_MARGIN_S = 1800  # boot + setup + upload, before the job starts
_PULL_MARGIN_S = 1200  # download of the outputs after the job ends
_SETUP_STALL_S = 2400  # ready -> launched must happen within this, or teardown
_FINISH_POLL_S = 60  # finisher probe interval
_UNREACHABLE_MAX_S = 1200  # ssh unreachable this long while launched -> teardown
_REMOTE_GRACE_S = 1800  # on-instance: exit-code file this old -> self-destroy
# Interruptible (bid) machines, 2026-12-09: Vast stops ("pauses") a machine whose bid is beaten; its disk is kept and it
# runs again when the bid wins again. The finisher then waits instead of destroying it, and when it runs again starts
# the job's runner once more (the job resumes from its own saved state). Not back within _OUTBID_WAIT_S: destroyed,
# and the job ends as "instance gone" (the caller may start it elsewhere).
_OUTBID_WAIT_S = 3600
_MAX_RELAUNCH = 4  # restarts of the runner on the same machine, in all
_START_RETRY_S = 600  # while paused: ask Vast to start it again this often (harmless if it is waiting for its bid)
_GONE_STATES = {"terminated", "destroyed"}
_PULL_TIMEOUT_S = 1500
_MAX_BUNDLE_BYTES = 500 * 1024 * 1024

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RUNS_DIR = _REPO_ROOT / "runs"
LOG_DIR = Path(os.environ.get("VAST_MCP_LOG_DIR", str(_REPO_ROOT / "logs" / "vast")))
_PREFLIGHT_PY = Path(
    os.environ.get(
        "MASTERLESS_PYTHON", str(Path.home() / ".venvs" / "masterless" / "bin" / "python")
    )
)

_FATAL_PATTERNS: tuple[str, ...] = (
    "cudaerrorlaunchfailure",
    "illegal memory access",
    "unspecified launch failure",
    "sigsegv",
    "segmentation fault",
    "device-side assert triggered",
    "cudaerrorsystemdrivermismatch",
    "cudaerrorcompatnotsupportedondevice",
    "nvrm: xid",
    "no cuda-capable device is detected",
    "communicate with the nvidia driver",
)
_FATAL_SCAN_OVERLAP = 256
_FATAL_TAIL_CHARS = 4000

_DEAD_STATES = {"exited", "terminated", "destroyed"}
_TERMINAL = {"succeeded", "failed"}

_SYNC_DEFAULT_EXCLUDES = [".git", "__pycache__", "*.pt", "data", "logs", ".ipynb_checkpoints"]
_BUNDLE_EXCLUDE_RE = re.compile(r"(^|/)(__pycache__|\.ipynb_checkpoints|\.git)(/|$)|\.pt$|\.pyc$")
# File names that may hold credentials: never bundled.
_SECRET_NAME_RE = re.compile(
    r"(^|/)(\.env[^/]*|[^/]*api[_-]?key[^/]*|[^/]*token[^/]*|[^/]*secret[^/]*|"
    r"credentials[^/]*|id_(rsa|ed25519|ecdsa)[^/]*|[^/]*\.pem|\.netrc)$",
    re.IGNORECASE,
)

# --- state (outside the repo; survives MCP restarts) ---
_STATE_DIR = (
    Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state")))
    / "masterless-vast"
)
_JOBS_DIR = _STATE_DIR / "jobs"
_ACTIVE_INSTANCE_PATH = Path.home() / ".config" / "masterless" / "active_instance.json"
_TWO_FAILURE_LIMIT = 2
_PROVISION_KEY = "__provision__"
_REMOTE_JOB_DIR = ".vastjob"  # under remote_root: runner, job.log, exit_code

_WATCHDOG: dict[int, subprocess.Popen] = {}


# ---------------------------------------------------------------------------
# Vast CLI, redaction, event log
# ---------------------------------------------------------------------------


def _run_vast(*args: str, timeout: int = 60) -> tuple[int, str, str]:
    proc = subprocess.run(
        [VAST_BIN, *args], capture_output=True, text=True, timeout=timeout
    )
    return proc.returncode, proc.stdout, proc.stderr


def _vast_json(*args: str, timeout: int = 60) -> Any:
    rc, out, err = _run_vast(*args, timeout=timeout)
    if rc != 0:
        raise RuntimeError(
            _redact(f"vastai {' '.join(args)} failed (rc={rc}): {err.strip() or out.strip()}")
        )
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        docs = [json.loads(line) for line in out.splitlines() if line.strip().startswith(("{", "["))]
        if len(docs) == 1:
            return docs[0]
        return docs


# Key names that carry credentials, e.g. Vast's instance_api_key.
_SECRET_KEY = r"[A-Za-z0-9_.-]*(?:api[_-]?key|token|secret|password)[A-Za-z0-9_.-]*"
_SECRET_PAIR_RE = re.compile(
    r"(?P<key>[\"']?" + _SECRET_KEY + r"[\"']?\s*[:=]\s*)"
    r"(?:(?P<q>[\"']).*?(?:(?P=q)|$)|(?P<val>\S+))",
    re.IGNORECASE | re.MULTILINE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_KEY_LITERAL: list[str] = []


def _load_key_literal() -> None:
    """Keep the account key in memory only, to mask it if it ever shows up."""
    if _KEY_LITERAL:
        return
    try:
        key = (Path.home() / ".config" / "vastai" / "vast_api_key").read_text().strip()
        if len(key) >= 16:
            _KEY_LITERAL.append(key)
    except OSError:
        pass


def _redact(text: str) -> str:
    """Mask every credential-like value in text (key=value, "key": "value",
    Bearer headers, Hugging Face tokens, and the account key itself)."""

    def _mask(m: re.Match[str]) -> str:
        if m.group("q"):
            return f"{m.group('key')}{m.group('q')}<redacted>{m.group('q')}"
        return f"{m.group('key')}<redacted>"

    text = str(text)
    _load_key_literal()
    for lit in _KEY_LITERAL:
        text = text.replace(lit, "<redacted>")
    text = _BEARER_RE.sub(r"\1<redacted>", text)
    text = _HF_TOKEN_RE.sub("<redacted>", text)
    return _SECRET_PAIR_RE.sub(_mask, text)


def _provision_event(contract_id: int | None, event: str, detail: str) -> None:
    """Append an event to logs/vast/provision.log (the durable record).

    The MCP client may time out while provisioning still runs, losing the
    tool's return value. Read this log after any timeout instead of retrying
    blind (a retry creates a second billed contract).
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "provision.log").open("a", encoding="utf-8") as fh:
        fh.write(
            f"{datetime.now().isoformat(timespec='seconds')} {event} "
            f"contract={contract_id} {_redact(detail)}\n"
        )


def _destroy(contract_id: int) -> None:
    try:
        _run_vast("destroy", "instance", str(contract_id), "-y", "--raw", timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _instance_alive(contract_id: int) -> bool | None:
    """True if the contract is listed and not dead, False if gone, None if unknown."""
    try:
        rows = _vast_json("show", "instances", "--raw", timeout=60)
    except (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError):
        return None
    if isinstance(rows, dict):
        rows = rows.get("instances") or rows.get("data") or []
    for r in rows:
        if not isinstance(r, dict):
            continue
        try:
            if int(r.get("id")) != int(contract_id):
                continue
        except (TypeError, ValueError):
            continue
        state = str(r.get("cur_state") or "").lower()
        actual = str(r.get("actual_status") or "").lower()
        return not (state in _DEAD_STATES or actual in _DEAD_STATES)
    return False


def _instance_state(contract_id: int) -> tuple[str | None, dict[str, Any]]:
    """("running" | "paused" | "gone" | None if unknown, the listing row). For interruptible machines: "paused" is
    listed, not destroyed, and not running (Vast stops a machine that was outbid; it keeps its disk)."""
    try:
        rows = _vast_json("show", "instances", "--raw", timeout=60)
    except (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError):
        return None, {}
    if isinstance(rows, dict):
        rows = rows.get("instances") or rows.get("data") or []
    for r in rows:
        if not isinstance(r, dict):
            continue
        try:
            if int(r.get("id")) != int(contract_id):
                continue
        except (TypeError, ValueError):
            continue
        state = str(r.get("cur_state") or "").lower()
        actual = str(r.get("actual_status") or "").lower()
        if state in _GONE_STATES or actual in _GONE_STATES:
            return "gone", r
        return ("running" if actual == "running" else "paused"), r
    return "gone", {}


def _destroy_confirmed(contract_id: int, attempts: int = 4) -> bool:
    """Destroy and check the account listing until the contract is gone."""
    for i in range(attempts):
        _destroy(contract_id)
        time.sleep(10 + 10 * i)
        if _instance_alive(contract_id) is False:
            _provision_event(contract_id, "destroy_confirmed", f"attempt={i + 1}")
            return True
    _provision_event(contract_id, "DESTROY_NOT_CONFIRMED", f"attempts={attempts}")
    return False


def _new_log_path(label: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(label))
    return LOG_DIR / f"remote_{safe}_{stamp}.log"


def _tail_lines(text: str, n: int) -> str:
    if n <= 0:
        return ""
    return "\n".join(text.splitlines()[-n:])


# ---------------------------------------------------------------------------
# Offers and account (read-only)
# ---------------------------------------------------------------------------


def _vast_name(name: str) -> str:
    return name.replace(" ", "_")


def _offer_row(r: dict[str, Any], gpu_class: str | None) -> dict[str, Any]:
    geo = str(r.get("geolocation") or "")
    return {
        "offer_id": int(r["id"]),
        "gpu_class": gpu_class,
        "gpu_name": r.get("gpu_name"),
        "vram_gb": round(float(r.get("gpu_ram", 0)) / 1024, 1),
        "dph_total": round(float(r.get("dph_total", 0)), 4),
        "cuda_max": r.get("cuda_max_good"),
        "driver": r.get("driver_version"),
        "reliability": round(float(r.get("reliability2") or r.get("reliability") or 0), 4),
        "location": geo,
        "inet_down_mbps": round(float(r.get("inet_down") or 0)),
        "inet_down_usd_per_gb": r.get("inet_down_cost"),
        "disk_space_gb": round(float(r.get("disk_space") or 0)),
        "verified": r.get("verification") == "verified" or r.get("verified"),
        "host_id": r.get("host_id"),
        "min_bid": r.get("min_bid"),
        "cpu_ram_gb": round(float(r.get("cpu_ram") or 0) / 1024),
    }




@mcp.tool()
def search_gpus(
    gpu_classes: list[str] | None = None,
    max_dph: float = 4.0,
    min_cuda: float = 13.0,
    min_reliability: float = 0.98,
    min_disk_gb: int = 120,
    min_inet_down_mbps: int = 1000,
    exclude_countries: list[str] | None = None,
    verified: bool = True,
    per_class: int = 10,
    interruptible: bool = False,
) -> dict[str, Any]:
    """Search Vast.ai on-demand (or, with interruptible=True, interruptible) offers for single data-centre GPUs for masterless jobs.

    gpu_classes: any of A100_80, H100_80 (SXM or PCIe), A100_40, H100_NVL
    (default A100_80, H100_80, A100_40). Filters: host driver supports CUDA
    >= min_cuda (Vast's cuda_vers, from the driver), reliability >= 
    min_reliability, verified hosts, disk >= min_disk_gb, download speed >=
    min_inet_down_mbps (model weights are 8-20 GB), price <= max_dph, and
    hosts outside exclude_countries (default ["CN"]: Hugging Face downloads
    are unreliable there). Pass 0 to drop the disk or download filter.

    Prices are dph_total in $/hour with storage for min_disk_gb included.
    Returns {query, classes: {class: [offers sorted by price, at most
    per_class]}}, each offer {offer_id, gpu_class, gpu_name, vram_gb,
    dph_total, cuda_max, driver, reliability, location, inet_down_mbps,
    inet_down_usd_per_gb, disk_space_gb, verified, host_id}. Read-only.
    """
    classes = list(gpu_classes or DEFAULT_GPU_CLASSES)
    unknown = [c for c in classes if c not in GPU_CLASSES]
    if unknown:
        return {"status": "error", "error": f"unknown gpu_classes {unknown}; known {sorted(GPU_CLASSES)}"}
    names = sorted({n for c in classes for n in GPU_CLASSES[c]["names"]})
    min_vram = min(GPU_CLASSES[c]["vram"][0] for c in classes)
    excl = [c.upper() for c in (["CN"] if exclude_countries is None else exclude_countries)]
    # Note: CLI 1.7.0 ignores "reliability2" in queries ("Unrecognized field"),
    # so filter on "reliability" here and re-check reliability2 below.
    query = (
        f"num_gpus=1 rentable=True reliability>={min_reliability} "
        f"cuda_vers>={min_cuda} dph<={max_dph} gpu_ram>={min_vram} "
        f"gpu_name in [{','.join(_vast_name(n) for n in names)}]"
    )
    if verified:
        query += " verified=True"
    if min_disk_gb > 0:
        query += f" disk_space>={min_disk_gb}"
    if min_inet_down_mbps > 0:
        query += f" inet_down>={min_inet_down_mbps}"
    if excl:
        query += f" geolocation notin [{','.join(excl)}]"
    rows = _vast_json(
        "search", "offers", query, "--storage", str(max(min_disk_gb, 5)),
        *(("--type", "bid") if interruptible else ()),
        "-o", "dph_total", "--limit", "400", "--raw", timeout=90,
    )
    if isinstance(rows, dict):
        rows = rows.get("offers", [rows])
    _remember_offers(rows)
    out: dict[str, list[dict[str, Any]]] = {c: [] for c in classes}
    for r in rows:
        try:
            vram = float(r.get("gpu_ram", 0)) / 1024
            rel = float(r.get("reliability2") or r.get("reliability") or 0)
            cuda = float(r.get("cuda_max_good") or 0)
            geo = str(r.get("geolocation") or "")
        except (TypeError, ValueError):
            continue
        if rel < min_reliability or cuda < min_cuda:
            continue
        if any(geo.upper().endswith(", " + c) or geo.upper() == c for c in excl):
            continue
        for c in classes:
            lo, hi = GPU_CLASSES[c]["vram"]
            if r.get("gpu_name") in GPU_CLASSES[c]["names"] and lo <= vram <= hi:
                try:
                    out[c].append(_offer_row(r, c))
                except (KeyError, TypeError, ValueError):
                    pass
                break
    for c in out:
        out[c].sort(key=lambda o: o["dph_total"])
        out[c] = out[c][: max(1, int(per_class))]
    return {"query": query, "storage_gb_priced": max(min_disk_gb, 5), "classes": out}


# Interruptible rentals: offer id -> bid in $/hour. A caller that wants an offer rented as interruptible puts its bid
# here before run_job / provision_gpu_instance (same process); the create call then passes --bid_price. An outbid
# instance is stopped by Vast; the finisher treats that as the end of the job (it destroys it and reports it).
# Price caps keep using the offer's on-demand listing price, which is higher than the bid, so they stay on the safe side.
BID_PRICES: dict[int, float] = {}


def _listing_dph(offer_id: int, offer: dict[str, Any]) -> float:
    """$/hour of an offer as it will be rented: the listing's dph_total, or for an interruptible rental (BID_PRICES)
    the bid plus the listing's storage cost."""
    if int(offer_id) in BID_PRICES:
        return float(BID_PRICES[int(offer_id)]) + float(offer.get("storage_total_cost") or 0)
    return float(offer.get("dph_total") or 0)


def _offer_by_id(offer_id: int, disk_gb: int) -> dict[str, Any] | None:
    """Read-only lookup of one offer's current listing, or None if it is gone.

    Vast's search ignores an "id=" filter (returns nothing), so look the
    offer up by its machine (remembered from the last search_gpus), then by
    a broad search over the known GPU names. Offer ids change often (the
    same machine was re-listed under a new id within minutes in testing):
    search again right before renting.
    """
    queries: list[str] = []
    try:
        cache = json.loads((_STATE_DIR / "last_search.json").read_text())
        mid = cache.get(str(int(offer_id)))
        if mid:
            queries.append(f"machine_id={int(mid)}")
    except (OSError, ValueError, TypeError):
        pass
    names = sorted({n for c in GPU_CLASSES.values() for n in c["names"]})
    queries.append(f"num_gpus=1 rentable=True gpu_name in [{','.join(_vast_name(n) for n in names)}]")
    for q in queries:
        try:
            rows = _vast_json(
                "search", "offers", q, "-n", "--storage", str(disk_gb), "--limit", "2000",
                "--raw", timeout=90,
            )
        except (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError):
            continue
        if isinstance(rows, dict):
            rows = rows.get("offers", [rows])
        for r in rows or []:
            if isinstance(r, dict) and str(r.get("id")) == str(offer_id):
                return r
    return None


def _remember_offers(rows: list[dict[str, Any]]) -> None:
    try:
        _STATE_DIR.mkdir(parents=True, exist_ok=True)
        (_STATE_DIR / "last_search.json").write_text(
            json.dumps({str(r["id"]): r.get("machine_id") for r in rows if isinstance(r, dict) and "id" in r})
        )
    except OSError:
        pass


@mcp.tool()
def account_balance() -> dict[str, Any]:
    """Show the Vast.ai account credit (read-only). Returns only the money fields."""
    try:
        user = _vast_json("show", "user", "--raw", timeout=60)
    except (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
        return {"status": "error", "error": _redact(str(exc))[:300]}
    if not isinstance(user, dict):
        return {"status": "error", "error": "unexpected reply shape"}
    keep = ("credit", "balance", "total_spend", "balance_threshold", "balance_threshold_enabled")
    return {"status": "ok", **{k: user.get(k) for k in keep if k in user}}


# ---------------------------------------------------------------------------
# Provisioning and teardown
# ---------------------------------------------------------------------------


def _ledger_path() -> Path:
    return _STATE_DIR / "failures.json"


def _failure_ledger() -> dict[str, int]:
    path = _ledger_path()
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def _write_ledger(led: dict[str, int]) -> None:
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _ledger_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(led, indent=1))
    os.replace(tmp, _ledger_path())


def _bump_failure(key: str) -> int:
    led = _failure_ledger()
    led[key] = led.get(key, 0) + 1
    _write_ledger(led)
    return led[key]


def _reset_failures(key: str) -> None:
    led = _failure_ledger()
    if led.pop(key, None) is not None:
        _write_ledger(led)


def _diagnosed_path() -> Path:
    return _STATE_DIR / "diagnosed.json"


def _diagnosed_keys() -> set[str]:
    path = _diagnosed_path()
    if path.is_file():
        try:
            return set(json.loads(path.read_text()))
        except json.JSONDecodeError:
            pass
    return set()


def _mark_diagnosed(key: str) -> None:
    pardons = _diagnosed_keys()
    pardons.add(key)
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    _diagnosed_path().write_text(json.dumps(sorted(pardons)))


def _consume_diagnosed(key: str) -> bool:
    """A diagnose_failure call on a failed job pardons exactly one relaunch."""
    pardons = _diagnosed_keys()
    if key not in pardons:
        return False
    pardons.discard(key)
    _diagnosed_path().write_text(json.dumps(sorted(pardons)))
    return True


def _two_failure_refusal(key: str, force: bool) -> dict[str, Any] | None:
    led = _failure_ledger()
    if force or led.get(key, 0) < _TWO_FAILURE_LIMIT or _consume_diagnosed(key):
        return None
    return {
        "status": "refused_two_failures",
        "key": key,
        "consecutive_failures": led[key],
        "error": (
            "two consecutive failures. Run diagnose_failure on the latest failed job "
            "(pardons exactly one relaunch), change one variable, or ask the owner "
            "before passing force=True"
        ),
    }


@mcp.tool()
def provision_gpu_instance(
    offer_id: int,
    disk_gb: int = DEFAULT_DISK_GB,
    image: str = DEFAULT_IMAGE,
    ttl_minutes: int = DEFAULT_TTL_MINUTES,
    max_usd: float = DEFAULT_MAX_USD,
    boot_max_s: int | None = None,
    fallback_offer_ids: list[int] | None = None,
    label: str = "masterless",
    force: bool = False,
) -> dict[str, Any]:
    """Rent a Vast.ai instance and block until it is SSH-ready, or destroy it.

    COSTS MONEY. run_job provisions by itself; use this only for diagnostics
    (an instance to probe with run_ssh_command), and tear it down after.

    Boot window, driven by Vast's actual_status (cur_state is only the
    requested state, "running" from the first second, so it is not timed):
      - loading (image pull): overall cap boot_max_s from create (default
        VAST_MCP_BOOT_MAX_S, 900 s).
      - running: the SSH port must accept TCP within 180 s of running, then
        an ssh login probe must pass (about 90 s). Otherwise destroyed.
    Early destroy: actual_status exited/offline/terminated/destroyed, or a
    fatal docker message (bad image, full disk, runtime create failure).
    Boot watchdog: armed as soon as create succeeds (boot cap + 120 s).

    Lifetime watchdog: on ready, a detached OS process destroys the contract
    after min(ttl_minutes, what max_usd buys at this price) minus the boot
    time, unless teardown_gpu_instance runs first. An offer whose price
    leaves under 10 minutes inside max_usd is refused before create.

    Fallback: offer_id first, then each fallback_offer_ids entry; the first
    ready one wins. "attempts" lists every offer tried. Two consecutive
    failed provisioning calls trip the two-failure rule (force=True only
    with the owner's approval).

    Returns {status: "ready", contract_id, ssh_host, ssh_port, ssh_command,
    dph, lifetime_minutes, watchdog_pid, boot_seconds, timeline, attempts}
    or a failure status (refused_*, create_failed, boot_failed_destroyed,
    boot_timeout_destroyed, ssh_auth_failed_destroyed) with error.
    """
    refusal = _two_failure_refusal(_PROVISION_KEY, force)
    if refusal:
        return refusal
    budget = _BOOT_MAX_S if boot_max_s is None else int(boot_max_s)
    offers = [int(offer_id), *(int(o) for o in (fallback_offer_ids or []))]
    attempts: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    for oid in offers:
        result = _provision_once(oid, disk_gb, image, ttl_minutes, budget, max_usd, label)
        attempts.append(
            {
                "offer_id": oid,
                "status": result.get("status"),
                "contract_id": result.get("contract_id"),
            }
        )
        if result.get("status") == "ready":
            break
    result["attempts"] = attempts
    if result.get("status") == "ready":
        _reset_failures(_PROVISION_KEY)
    elif any(a["status"] not in ("refused_over_budget", "refused_offer_gone") for a in attempts):
        result["consecutive_provision_failures"] = _bump_failure(_PROVISION_KEY)
    return result


def _provision_once(
    offer_id: int,
    disk_gb: int,
    image: str,
    ttl_minutes: int,
    boot_max_s: int,
    max_usd: float,
    label: str,
) -> dict[str, Any]:
    """One create-and-boot attempt on a single offer. See provision_gpu_instance."""
    offer = _offer_by_id(offer_id, disk_gb)
    if offer is not None:
        dph0 = _listing_dph(offer_id, offer)
        if dph0 > 0 and max_usd / dph0 * 60 < 10:
            return {
                "status": "refused_over_budget",
                "offer_id": offer_id,
                "error": f"offer costs ${dph0:.3f}/h; max_usd ${max_usd} buys under 10 minutes",
            }
    rc, out, err = _run_vast(
        "create",
        "instance",
        str(offer_id),
        "--image",
        image,
        "--disk",
        str(disk_gb),
        "--label",
        re.sub(r"[^A-Za-z0-9_.:-]", "_", label)[:60],
        *(("--bid_price", f"{BID_PRICES[int(offer_id)]:.4f}") if int(offer_id) in BID_PRICES else ()),
        "--raw",
        timeout=_CREATE_TIMEOUT_S,
    )
    resp: dict[str, Any] = {}
    try:
        parsed = json.loads(out)
        resp = parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"new_contract['\"]?\s*[:=]\s*(\d+)", out)
        if match:
            resp = {"new_contract": int(match.group(1))}
    contract_id = resp.get("new_contract")

    if resp.get("success") is not True:
        stale_destroyed = False
        if contract_id:
            _destroy(int(contract_id))
            stale_destroyed = True
        _provision_event(
            contract_id,
            "create_failed",
            f"offer={offer_id} stale_destroyed={stale_destroyed} "
            f"err={(err.strip() or out.strip())[:200]}",
        )
        return {
            "status": "create_failed",
            "offer_id": offer_id,
            "error": _redact(err.strip() or out.strip() or f"vastai exited rc={rc}"),
            "destroyed_stale_contract": stale_destroyed,
        }
    if not contract_id:
        _provision_event(None, "create_failed", "success without new_contract")
        return {
            "status": "create_failed",
            "offer_id": offer_id,
            "error": "create reported success but returned no new_contract id",
        }
    contract_id = int(contract_id)
    _provision_event(contract_id, "created", f"offer={offer_id} image={image} disk={disk_gb}")

    # Boot watchdog: armed the moment a contract exists, so a crash or hang
    # below still destroys it. The lifetime watchdog only replaces it on ready.
    _spawn_ttl_watchdog(contract_id, boot_max_s + _BOOT_WATCHDOG_MARGIN_S)

    t0 = time.monotonic()
    timeline: list[dict[str, Any]] = []
    prev_key: tuple[str, str] | None = None
    show_errors = 0
    running_since: float | None = None
    state = "unknown"
    actual = ""
    msg = ""
    host: Any = None
    port: Any = None
    dph = 0.0
    verdict = ""  # ready | auth_failed | boot_failed | boot_timeout
    phase = "loading"
    try:
        while True:
            now = time.monotonic()
            elapsed = now - t0
            try:
                inst = _vast_json(
                    "show", "instance", str(contract_id), "--raw", timeout=30
                )
            except (RuntimeError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
                show_errors += 1
                if show_errors == 1:
                    _provision_event(
                        contract_id, "show_error", f"t={elapsed:.0f}s {exc}"
                    )
                inst = None
            if isinstance(inst, dict):
                actual = str(inst.get("actual_status") or "").lower()
                intended = str(
                    inst.get("cur_state") or inst.get("intended_status") or ""
                ).lower()
                msg = _redact(str(inst.get("status_msg") or "")[:300])
                try:
                    dph = float(inst.get("dph_total") or dph)
                except (TypeError, ValueError):
                    pass
                state = actual or intended or "unknown"
                if (state, msg) != prev_key:
                    prev_key = (state, msg)
                    if len(timeline) < 30:
                        timeline.append(
                            {
                                "t_s": round(elapsed, 1),
                                "state": state,
                                "status_msg": msg,
                            }
                        )
                    _provision_event(
                        contract_id,
                        "state",
                        f"t={elapsed:.0f}s actual={actual or '-'} "
                        f"intended={intended or '-'} msg={msg}",
                    )
                if actual in _DEAD_STATES or actual == "offline":
                    verdict = "boot_failed"
                    break
                if any(p in msg.lower() for p in _FATAL_STATUS_MSG):
                    verdict = "boot_failed"
                    break
                running = actual == "running"
                # Without actual_status the requested state is the only signal,
                # and it reads "running" from the first second. Use it for the
                # TCP probe only; it must not start the post-running SSH clock.
                probe = running or (not actual and intended == "running")
                if running and running_since is None:
                    running_since = now
                host = inst.get("ssh_host")
                port = inst.get("ssh_port")
                if probe and host and port:
                    tcp_ok = False
                    try:
                        with socket.create_connection(
                            (str(host), int(port)), timeout=_SOCKET_PROBE_TIMEOUT_S
                        ):
                            tcp_ok = True
                    except OSError:
                        pass
                    if tcp_ok:
                        verdict = (
                            "ready"
                            if _ssh_auth_ready(str(host), int(port))
                            else "auth_failed"
                        )
                        break
            if (
                running_since is not None
                and now - running_since > _SSH_READY_TIMEOUT_S
            ):
                verdict, phase = "boot_timeout", "running_no_ssh"
                break
            if now - t0 > boot_max_s:
                verdict = "boot_timeout"
                phase = "loading" if running_since is None else "running_no_ssh"
                break
            time.sleep(_POLL_INTERVAL_S)

        if verdict == "ready":
            boot_seconds = round(time.monotonic() - t0, 1)
            lifetime_min = float(ttl_minutes)
            if dph > 0:
                lifetime_min = min(lifetime_min, max_usd / dph * 60 - boot_seconds / 60)
            if lifetime_min < 10:
                verdict = "over_budget"
            else:
                _cancel_ttl_watchdog(contract_id)
                watchdog_pid = _spawn_ttl_watchdog(contract_id, int(lifetime_min * 60))
                _record_active_instance(
                    contract_id, str(host), int(port), image, lifetime_min, dph
                )
                _provision_event(
                    contract_id,
                    "ready",
                    f"lifetime={lifetime_min:.1f}m dph={dph:.4f} watchdog_pid={watchdog_pid} "
                    f"ssh={host}:{port} boot_s={boot_seconds}",
                )
                return {
                    "status": "ready",
                    "contract_id": contract_id,
                    "ssh_host": str(host),
                    "ssh_port": int(port),
                    "ssh_command": (
                        f"ssh -p {int(port)} "
                        f"-o StrictHostKeyChecking=no {SSH_USER}@{host}"
                    ),
                    "dph": dph,
                    "lifetime_minutes": round(lifetime_min, 1),
                    "watchdog_pid": watchdog_pid,
                    "boot_seconds": boot_seconds,
                    "created_ts": time.time() - boot_seconds,
                    "timeline": timeline,
                    "last_state": state,
                }
    except Exception as exc:
        # Any unexpected error must not leave a billed instance behind.
        _destroy(contract_id)
        _cancel_ttl_watchdog(contract_id)
        _provision_event(
            contract_id,
            "provision_exception_destroyed",
            _redact(f"{type(exc).__name__}: {exc}"),
        )
        raise

    boot_seconds = round(time.monotonic() - t0, 1)
    if verdict == "over_budget":
        _destroy(contract_id)
        _cancel_ttl_watchdog(contract_id)
        _provision_event(contract_id, "over_budget_destroyed", f"dph={dph} max_usd={max_usd}")
        return {
            "status": "boot_failed_destroyed",
            "contract_id": contract_id,
            "boot_seconds": boot_seconds,
            "error": f"price ${dph:.3f}/h leaves under 10 minutes inside max_usd ${max_usd}; destroyed",
        }
    if verdict == "auth_failed":
        _destroy(contract_id)
        _cancel_ttl_watchdog(contract_id)
        _provision_event(
            contract_id,
            "ssh_auth_failed_destroyed",
            f"ssh={host}:{port} auth probe failed after "
            f"{_SSH_AUTH_PROBE_ATTEMPTS} attempts x "
            f"{_SSH_AUTH_PROBE_DELAY_S}s boot_s={boot_seconds}",
        )
        return {
            "status": "ssh_auth_failed_destroyed",
            "contract_id": contract_id,
            "ssh_host": str(host),
            "ssh_port": int(port),
            "last_state": state,
            "last_status_msg": msg,
            "boot_seconds": boot_seconds,
            "timeline": timeline,
            "show_errors": show_errors,
            "error": _redact(
                "ssh auth failed after TCP readiness: container key "
                f"injection broken; instance {contract_id} destroyed"
            ),
        }

    _destroy(contract_id)
    _cancel_ttl_watchdog(contract_id)
    if verdict == "boot_failed":
        _provision_event(
            contract_id,
            "boot_failed_destroyed",
            f"actual={actual or '-'} msg={msg or '-'} boot_s={boot_seconds}",
        )
        return {
            "status": "boot_failed_destroyed",
            "contract_id": contract_id,
            "last_state": state,
            "last_status_msg": msg,
            "boot_seconds": boot_seconds,
            "timeline": timeline,
            "show_errors": show_errors,
            "error": _redact(
                f"instance {contract_id} failed to boot "
                f"(actual_status={actual or '-'}, status_msg={msg or '-'}); "
                "destroyed to prevent zombie billing"
            ),
        }
    window_s = boot_max_s if phase == "loading" else _SSH_READY_TIMEOUT_S
    _provision_event(
        contract_id,
        "boot_timeout_destroyed",
        f"last_state={state} window={window_s}s phase={phase} "
        f"boot_s={boot_seconds}",
    )
    if phase == "loading":
        reason = f"image still {state} after {boot_max_s}s (boot cap)"
    else:
        reason = (
            f"SSH socket unreachable within {_SSH_READY_TIMEOUT_S}s "
            "after Vast reported running"
        )
    return {
        "status": "boot_timeout_destroyed",
        "contract_id": contract_id,
        "last_state": state,
        "last_status_msg": msg,
        "phase": phase,
        "boot_seconds": boot_seconds,
        "timeline": timeline,
        "show_errors": show_errors,
        "error": _redact(
            f"{reason}; instance {contract_id} destroyed to prevent zombie billing"
        ),
    }


@mcp.tool()
def teardown_gpu_instance(contract_id: int) -> dict[str, Any]:
    """Destroy a Vast.ai instance by contract id.

    Cancels the contract's watchdog first (if this server armed it).
    Idempotent: a 404 / "not found" reply resolves to already_destroyed.
    Check the contract id against list_active_instances before calling: a
    SwitchNet session once destroyed the wrong, healthy instance.
    """
    watchdog_cancelled = _cancel_ttl_watchdog(contract_id)
    _clear_active_instance(contract_id)
    try:
        rc, out, err = _run_vast(
            "destroy", "instance", str(contract_id), "-y", "--raw", timeout=60
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "contract_id": contract_id,
            "watchdog_cancelled": watchdog_cancelled,
            "error": "vastai destroy timed out after 60s; check list_active_instances",
        }
    _provision_event(contract_id, "teardown", f"rc={rc}")
    combined = f"{out} {err}".lower()
    if "404" in combined or "not found" in combined or "no such" in combined:
        return {
            "status": "already_destroyed",
            "contract_id": contract_id,
            "watchdog_cancelled": watchdog_cancelled,
        }
    payload: Any = None
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        pass
    if isinstance(payload, dict) and payload.get("error") is True:
        return {
            "status": "error",
            "contract_id": contract_id,
            "watchdog_cancelled": watchdog_cancelled,
            "error": _redact(str(payload.get("msg") or err.strip() or out.strip())),
        }
    if rc == 0:
        return {
            "status": "destroyed",
            "contract_id": contract_id,
            "watchdog_cancelled": watchdog_cancelled,
        }
    return {
        "status": "error",
        "contract_id": contract_id,
        "watchdog_cancelled": watchdog_cancelled,
        "error": _redact(err.strip() or out.strip() or f"vastai exited rc={rc}"),
    }


@mcp.tool()
def list_active_instances() -> dict[str, Any]:
    """Audit the Vast.ai account: all live instances and the burn rate ($/h).

    Filters out destroyed / terminated / exited contracts. Returns {count,
    total_hourly_burn_rate, instances: [{contract_id, gpu_name, status,
    label, ssh_host, ssh_port, dph, age_hours}]}. Every task that used Vast
    ends with this at count 0 (COMPUTE.md: Vast has no reaper).
    """
    rows = _vast_json("show", "instances", "--raw", timeout=60)
    if isinstance(rows, dict):
        rows = rows.get("instances") or rows.get("data") or []
    instances = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        try:
            contract_id = int(r["id"])
        except (KeyError, TypeError, ValueError):
            continue
        state = str(r.get("cur_state") or r.get("cur_status") or "").lower()
        actual = str(r.get("actual_status") or "").lower()
        if state in _DEAD_STATES or actual in _DEAD_STATES:
            continue
        try:
            dph = float(r.get("dph_total") or 0.0)
        except (TypeError, ValueError):
            dph = 0.0
        try:
            age_h = round((time.time() - float(r.get("start_date"))) / 3600, 2)
        except (TypeError, ValueError):
            age_h = None
        instances.append(
            {
                "contract_id": contract_id,
                "gpu_name": r.get("gpu_name") or r.get("gpu_arch"),
                "status": actual or state,
                "label": r.get("label"),
                "ssh_host": r.get("ssh_host"),
                "ssh_port": r.get("ssh_port"),
                "dph": dph,
                "age_hours": age_h,
            }
        )
    total = round(sum(i["dph"] for i in instances), 6)
    return {
        "count": len(instances),
        "total_hourly_burn_rate": total,
        "instances": instances,
    }


# ---------------------------------------------------------------------------
# SSH execution (unchanged from SwitchNet)
# ---------------------------------------------------------------------------


def _default_ssh_key() -> str | None:
    home = Path.home() / ".ssh"
    for name in _SSH_KEY_CANDIDATES:
        candidate = home / name
        if candidate.is_file():
            return str(candidate)
    return None


def _ssh_cmd_options(port: int, key_path: str | None) -> list[str]:
    opts = ["-p", str(int(port)), "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes"]
    if key_path:
        opts += ["-i", key_path]
    return opts


def _ssh_auth_ready(host: str, port: int) -> bool:
    """True if a trivial ssh command authenticates (retried ~90s total).

    Runs after the TCP gate passes; guards against containers whose key
    injection is broken (port open, publickey rejected forever). Uses the
    same identity selection as run_ssh_command/sync_files.
    """
    cmd = [
        "ssh",
        *_ssh_cmd_options(port, _default_ssh_key()),
        "-o",
        "ConnectTimeout=10",
        f"{SSH_USER}@{host}",
        "echo SSH_OK",
    ]
    for attempt in range(_SSH_AUTH_PROBE_ATTEMPTS):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=_SSH_AUTH_PROBE_TIMEOUT_S,
            )
            if proc.returncode == 0 and "SSH_OK" in (proc.stdout or ""):
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
        if attempt + 1 < _SSH_AUTH_PROBE_ATTEMPTS:
            time.sleep(_SSH_AUTH_PROBE_DELAY_S)
    return False


def _wrap_remote_command(command: str) -> str:
    """Force unbuffered line-buffered execution + in-band exit-code marker."""
    return (
        "export PYTHONUNBUFFERED=1; "
        f"stdbuf -oL -eL bash -c {shlex.quote(command)} ; "
        f'echo "{_EXIT_CODE_MARKER}$?"'
    )


def _scan_fatal(chunk: str, overlap: str) -> str | None:
    hay = (overlap + chunk).lower()
    for pattern in _FATAL_PATTERNS:
        if pattern in hay:
            return pattern
    return None


def _tail_chars(text: str) -> str:
    return text[-_FATAL_TAIL_CHARS:]


def _ssh_stream_exec(
    host: str,
    port: int,
    wrapped: str,
    timeout_seconds: int,
    key_path: str | None,
    on_chunk: Callable[[str], None],
    check_fatal: bool = True,
) -> tuple[str, str, int, str | None]:
    """Stream command output over paramiko, aborting early on fatal patterns.

    on_chunk is invoked with each raw chunk (stdout and stderr, arrival
    order) for live log archiving. Returns (stdout, stderr, returncode,
    abort_reason). abort_reason is None on normal completion, the matched
    pattern on early abort, or "timeout after Ns" on deadline expiry.
    check_fatal=False disables the fatal-pattern abort for structured reads
    whose legitimate content can match a fatal pattern (e.g. poll_job
    reading a manifest that documents a CUDA error).
    """
    if paramiko is None:
        raise ImportError("paramiko is not installed")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            host,
            port=port,
            username=SSH_USER,
            key_filename=key_path,
            timeout=15,
            banner_timeout=30,
            auth_timeout=30,
            allow_agent=False,
            look_for_keys=False,
        )
        transport = client.get_transport()
        if transport is None:
            raise ConnectionError("paramiko transport failed to open")
        transport.set_keepalive(30)
        channel = transport.open_session(timeout=15)
        channel.settimeout(timeout_seconds)
        channel.exec_command(wrapped)

        out_parts: list[str] = []
        err_parts: list[str] = []
        overlap = ""
        abort_reason: str | None = None
        deadline = time.monotonic() + timeout_seconds

        def drain() -> None:
            nonlocal overlap, abort_reason
            while channel.recv_ready():
                chunk = channel.recv(_CHUNK_BYTES).decode("utf-8", errors="replace")
                hit = _scan_fatal(chunk, overlap) if check_fatal else None
                overlap = (overlap + chunk)[-_FATAL_SCAN_OVERLAP:]
                out_parts.append(chunk)
                on_chunk(chunk)
                if hit and abort_reason is None:
                    abort_reason = hit
            while channel.recv_stderr_ready():
                chunk = channel.recv_stderr(_CHUNK_BYTES).decode(
                    "utf-8", errors="replace"
                )
                hit = _scan_fatal(chunk, overlap) if check_fatal else None
                overlap = (overlap + chunk)[-_FATAL_SCAN_OVERLAP:]
                err_parts.append(chunk)
                on_chunk(chunk)
                if hit and abort_reason is None:
                    abort_reason = hit

        while True:
            drain()
            if abort_reason is not None:
                channel.close()
                break
            if (
                channel.exit_status_ready()
                and not channel.recv_ready()
                and not channel.recv_stderr_ready()
            ):
                drain()
                break
            if time.monotonic() >= deadline:
                channel.close()
                abort_reason = f"timeout after {timeout_seconds}s"
                break
            time.sleep(0.05)

        status = int(channel.recv_exit_status()) if channel.exit_status_ready() else -1
        out = "".join(out_parts)
        err = "".join(err_parts)
        if abort_reason is not None:
            out, err = _tail_chars(out), _tail_chars(err)
        return out, err, status, abort_reason
    finally:
        client.close()


def _ssh_stream_subprocess(
    host: str,
    port: int,
    wrapped: str,
    timeout_seconds: int,
    key_path: str | None,
    on_chunk: Callable[[str], None],
    check_fatal: bool = True,
) -> tuple[str, str, int, str | None]:
    """System-ssh fallback of _ssh_stream_exec with the same contract."""
    cmd = ["ssh", *_ssh_cmd_options(port, key_path), f"{SSH_USER}@{host}", wrapped]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    out_parts: list[str] = []
    err_parts: list[str] = []
    overlap = ""
    abort_reason: str | None = None
    deadline = time.monotonic() + timeout_seconds
    sel = selectors.DefaultSelector()
    for label, stream in (("out", proc.stdout), ("err", proc.stderr)):
        assert stream is not None
        sel.register(stream, selectors.EVENT_READ, label)
    open_fds = {proc.stdout.fileno(), proc.stderr.fileno()}
    try:
        while open_fds:
            for key, _ in sel.select(timeout=0.2):
                data = os.read(key.fileobj.fileno(), _CHUNK_BYTES)
                if not data:
                    open_fds.discard(key.fileobj.fileno())
                    sel.unregister(key.fileobj)
                    continue
                chunk = data.decode("utf-8", errors="replace")
                hit = _scan_fatal(chunk, overlap) if check_fatal else None
                overlap = (overlap + chunk)[-_FATAL_SCAN_OVERLAP:]
                (out_parts if key.data == "out" else err_parts).append(chunk)
                on_chunk(chunk)
                if hit and abort_reason is None:
                    abort_reason = hit
            if abort_reason is not None:
                proc.kill()
                break
            if time.monotonic() >= deadline:
                proc.kill()
                abort_reason = f"timeout after {timeout_seconds}s"
                break
    finally:
        sel.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    status = proc.returncode if proc.returncode is not None else -1
    if abort_reason is not None:
        status = -1
    out = "".join(out_parts)
    err = "".join(err_parts)
    if abort_reason is not None:
        out, err = _tail_chars(out), _tail_chars(err)
    return out, err, status, abort_reason


def _ssh_exec(
    ssh_host: str,
    ssh_port: int,
    command: str,
    timeout_seconds: int,
    log_label: str,
    tail_lines: int = _DEFAULT_TAIL_LINES,
    full_output: bool = False,
    check_fatal: bool = True,
) -> dict[str, Any]:
    """Core streaming ssh execution used by run_ssh_command and job workers."""
    log_path = _new_log_path(log_label)
    log_file = log_path.open("w", encoding="utf-8")
    total_lines = 0

    def on_chunk(chunk: str) -> None:
        nonlocal total_lines
        total_lines += chunk.count("\n")
        log_file.write(_redact(chunk))
        log_file.flush()

    key_path = _default_ssh_key()
    try:
        try:
            out, err, status, abort_reason = _ssh_stream_exec(
                ssh_host,
                int(ssh_port),
                _wrap_remote_command(command),
                timeout_seconds,
                key_path,
                on_chunk,
                check_fatal,
            )
        except (ImportError, *_SSH_TRANSPORT_ERRORS) as exc:
            try:
                out, err, status, abort_reason = _ssh_stream_subprocess(
                    ssh_host,
                    int(ssh_port),
                    _wrap_remote_command(command),
                    timeout_seconds,
                    key_path,
                    on_chunk,
                    check_fatal,
                )
            except (OSError, subprocess.SubprocessError) as fallback_exc:
                return {
                    "stdout": "",
                    "stderr": (
                        f"ssh transport failed (paramiko: {exc}; "
                        f"fallback: {fallback_exc})"
                    ),
                    "exit_code": -1,
                    "returncode": -1,
                    "total_lines": total_lines,
                    "log_file_path": str(log_path),
                    "truncated": False,
                    "aborted": False,
                    "abort_reason": None,
                }
    finally:
        log_file.close()

    match = re.search(r"EXIT_CODE:(\d+)\s*$", out)
    if match:
        exit_code = int(match.group(1))
        out = out[: match.start()]
    else:
        exit_code = status if status is not None else -1
    if abort_reason is not None:
        exit_code = -1

    truncated = not full_output
    stdout_out = out if full_output else _tail_lines(out, tail_lines)
    stderr_out = err if full_output else _tail_lines(err, tail_lines)
    return {
        "stdout": _redact(stdout_out),
        "stderr": _redact(stderr_out),
        "exit_code": exit_code,
        "returncode": exit_code,
        "total_lines": total_lines,
        "log_file_path": str(log_path),
        "truncated": truncated,
        "aborted": abort_reason is not None,
        "abort_reason": abort_reason,
    }


@mcp.tool()
def run_ssh_command(
    ssh_host: str,
    ssh_port: int,
    command: str,
    timeout_seconds: int = 600,
    contract_id: int | None = None,
    tail_lines: int = _DEFAULT_TAIL_LINES,
    full_output: bool = False,
) -> dict[str, Any]:
    """Run a shell command on a Vast.ai instance over direct SSH (diagnostics only).

    For probes and diagnosis, never to run a job: jobs go through run_job,
    which guarantees the instance is destroyed when the job ends.

    Never uses `vastai execute` (HTTP 400 on current CLI versions).
    Authenticates with the default SSH identity (~/.ssh/id_ed25519 or
    ~/.ssh/id_rsa, root by default). The command runs unbuffered
    (PYTHONUNBUFFERED=1, stdbuf -oL -eL) and output is streamed as chunks
    arrive. A `; echo "EXIT_CODE:$?"` sentinel is appended in-band so the
    exit code survives transport issues.

    Context-efficient logging: the full raw stream is archived to
    logs/vast/remote_<contract_id>_<timestamp>.log while the tool response
    carries only the last `tail_lines` (default 80) plus total_lines,
    log_file_path and truncated. Pass full_output=True to override
    truncation.

    Fatal CUDA/driver patterns (cudaErrorLaunchFailure, illegal memory
    access, SIGSEGV, device-side assert, driver traps) abort immediately:
    the trailing buffer is captured and returned with aborted=true
    instead of waiting out the timeout.

    Returns {stdout, stderr, exit_code, returncode, total_lines,
    log_file_path, truncated, aborted, abort_reason}.
    """
    label = contract_id if contract_id is not None else ssh_host
    return _ssh_exec(
        ssh_host,
        ssh_port,
        command,
        timeout_seconds,
        label,
        tail_lines=tail_lines,
        full_output=full_output,
    )


def _do_rsync(
    ssh_host: str,
    ssh_port: int,
    local_path: str,
    remote_path: str,
    direction: str,
    excludes: list[str],
    timeout_seconds: int = 600,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Core rsync+ssh transfer used by sync_files and the job worker."""
    key_path = _default_ssh_key()
    ssh_transport = "ssh -p {} -o StrictHostKeyChecking=no -o BatchMode=yes{}".format(
        int(ssh_port),
        f" -i {key_path}" if key_path else "",
    )
    cmd = [
        "rsync",
        "-avz",
        "--stats",
        "--itemize-changes",
        "--mkpath",
        "-e",
        ssh_transport,
    ]
    for pattern in excludes:
        cmd += ["--exclude", pattern]
    if dry_run:
        cmd.append("--dry-run")
    remote = f"{SSH_USER}@{ssh_host}:{remote_path}"
    cmd += [local_path, remote] if direction == "push" else [remote, local_path]

    log_path = _new_log_path(f"sync_{direction}")
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_seconds
        )
        out, err, exit_code = proc.stdout, proc.stderr, proc.returncode
    except (subprocess.TimeoutExpired, OSError) as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"rsync failed: {exc}\n", encoding="utf-8")
        return {
            "status": "error",
            "exit_code": -1,
            "output_tail": f"rsync failed: {exc}",
            "log_file_path": str(log_path),
            "files_transferred": 0,
            "total_bytes_transferred": 0,
        }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(_redact(out + err), encoding="utf-8")

    files = 0
    total_bytes = 0
    for line in out.splitlines():
        m = re.match(r"Number of regular files transferred:\s*([\d,]+)", line)
        if m:
            files = int(m.group(1).replace(",", ""))
        m = re.match(r"Total transferred file size:\s*([\d,]+)", line)
        if m:
            total_bytes = int(m.group(1).replace(",", ""))
    if files == 0:
        files = sum(1 for l in out.splitlines() if l.startswith(">f"))
    return {
        "status": "synced" if exit_code == 0 else "error",
        "exit_code": exit_code,
        "output_tail": _redact(_tail_lines((out + err).strip(), 30)),
        "log_file_path": str(log_path),
        "files_transferred": files,
        "total_bytes_transferred": total_bytes,
    }


@mcp.tool()
def sync_files(
    ssh_host: str,
    ssh_port: int,
    local_path: str,
    remote_path: str,
    direction: str = "push",
    exclude: list[str] | None = None,
    timeout_seconds: int = 600,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fast code/artifact transfer over rsync+SSH using the default identity.

    direction="push" copies local_path -> remote_path on the instance;
    direction="pull" copies remote_path -> local_path. Trailing "/" follows
    standard rsync content-vs-directory semantics. Default excludes:
    [".git", "__pycache__", "*.pt", "data", "logs", ".ipynb_checkpoints"].
    The PyTorch image has no rsync: install it first with run_ssh_command
    (apt-get install -y rsync). run_job does not need rsync (tar over ssh).
    A pull must land under the repo's runs/ or logs/ folder.

    Returns {status, direction, local_path, remote_path, dry_run,
    files_transferred, total_bytes_transferred, exit_code, output_tail,
    log_file_path}.
    """
    if direction not in ("push", "pull"):
        return {
            "status": "error",
            "error": f"direction must be 'push' or 'pull', got {direction!r}",
            "exit_code": -1,
        }
    excludes = _SYNC_DEFAULT_EXCLUDES if exclude is None else list(exclude)
    if direction == "pull":
        dest = Path(local_path).expanduser().resolve()
        if not any(dest.is_relative_to(d) for d in (_RUNS_DIR, _REPO_ROOT / "logs")):
            return {"status": "error", "error": "pull destination must be under runs/ or logs/", "exit_code": -1}
    core = _do_rsync(
        ssh_host,
        ssh_port,
        local_path,
        remote_path,
        direction,
        excludes,
        timeout_seconds=timeout_seconds,
        dry_run=dry_run,
    )
    return {
        "status": core["status"],
        "direction": direction,
        "local_path": local_path,
        "remote_path": remote_path,
        "dry_run": dry_run,
        "files_transferred": core["files_transferred"],
        "total_bytes_transferred": core["total_bytes_transferred"],
        "exit_code": core["exit_code"],
        "output_tail": core["output_tail"],
        "log_file_path": core["log_file_path"],
    }


def _spawn_ttl_watchdog(contract_id: int, ttl_seconds: int) -> int:
    """Arm a detached OS-level deadman that destroys the contract on expiry.

    The watchdog is a detached subprocess (own session), so it survives
    MCP server exit and fires `vastai destroy instance <id> -y` even if
    the agent session hangs or dies. Registration is logged to
    logs/vast/watchdog.log.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    watchdog_log = LOG_DIR / "watchdog.log"
    vast = shlex.quote(VAST_BIN)
    log = shlex.quote(str(watchdog_log))
    inner = (
        f"sleep {int(ttl_seconds)}; "
        f"{vast} destroy instance {int(contract_id)} -y --raw >> {log} 2>&1; "
        f'echo "$(date -Is) watchdog FIRED contract={int(contract_id)} '
        f'ttl={int(ttl_seconds)}s" >> {log}'
    )
    proc = subprocess.Popen(
        ["bash", "-c", inner],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    _WATCHDOG[int(contract_id)] = proc
    with watchdog_log.open("a", encoding="utf-8") as fh:
        fh.write(
            f"{datetime.now().isoformat(timespec='seconds')} watchdog ARMED "
            f"contract={int(contract_id)} ttl={int(ttl_seconds)}s pid={proc.pid}\n"
        )
    return proc.pid


def _cancel_ttl_watchdog(contract_id: int) -> bool:
    proc = _WATCHDOG.pop(int(contract_id), None)
    if proc is None:
        return False
    proc.poll()
    if proc.returncode is not None:
        return False
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _reap_watchdogs() -> None:
    for proc in list(_WATCHDOG.values()):
        proc.poll()



def _ssh_quick(
    ssh_host: str,
    ssh_port: int,
    command: str,
    timeout_seconds: int = 60,
    full_output: bool = False,
    check_fatal: bool = True,
) -> tuple[int, str]:
    """One-shot small ssh exec: (exit_code, stdout)."""
    res = _ssh_exec(
        ssh_host,
        ssh_port,
        command,
        timeout_seconds,
        "quick",
        tail_lines=40,
        full_output=full_output,
        check_fatal=check_fatal,
    )
    return res["exit_code"], res["stdout"]


def _kill_watchdog_pid(pid: int | None, contract_id: int | None) -> bool:
    """Stop a watchdog armed by another process (the server that provisioned).

    Only kills when /proc/<pid>/cmdline is that contract's destroy command,
    so a reused pid is never hit.
    """
    if not pid or not contract_id:
        return False
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return False
    if f"destroy instance {int(contract_id)} " not in cmd:
        return False
    try:
        os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _record_active_instance(
    contract_id: int, ssh_host: str, ssh_port: int, image: str, lifetime_min: float, dph: float
) -> None:
    """Note the live contract in ~/.config/masterless/active_instance.json."""
    try:
        _ACTIVE_INSTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _ACTIVE_INSTANCE_PATH.write_text(
            json.dumps(
                {
                    "contract_id": int(contract_id),
                    "ssh_host": ssh_host,
                    "ssh_port": int(ssh_port),
                    "image": image,
                    "dph": dph,
                    "lifetime_minutes": round(float(lifetime_min), 1),
                    "recorded": datetime.now().isoformat(timespec="seconds"),
                },
                indent=1,
            )
        )
    except OSError:
        pass


def _clear_active_instance(contract_id: int) -> None:
    try:
        active = json.loads(_ACTIVE_INSTANCE_PATH.read_text())
        if int(active.get("contract_id", -1)) == int(contract_id):
            _ACTIVE_INSTANCE_PATH.unlink()
    except (OSError, ValueError, TypeError):
        pass


# ---------------------------------------------------------------------------
# Job state (one JSON per job under ~/.local/state/masterless-vast/jobs/,
# read-modify-write under a file lock: the server's worker thread and the
# detached finisher both update it)
# ---------------------------------------------------------------------------


class _JobLock:
    def __init__(self, job_id: str) -> None:
        _JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self.path = _JOBS_DIR / f"{job_id}.lock"
        self.fh: Any = None

    def __enter__(self) -> "_JobLock":
        self.fh = self.path.open("a")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc: Any) -> None:
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def _job_path(job_id: str) -> Path:
    return _JOBS_DIR / f"{job_id}.json"


def _read_job(job_id: str) -> dict[str, Any] | None:
    path = _job_path(job_id)
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _write_job(rec: dict[str, Any]) -> None:
    _JOBS_DIR.mkdir(parents=True, exist_ok=True)
    rec["updated_ts"] = time.time()
    path = _job_path(rec["job_id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, path)


def _update_job(job_id: str, **fields: Any) -> dict[str, Any] | None:
    """Merge fields into the job record. Never touches a finishing/finished job,
    returns None in that case (the caller then stops its work)."""
    with _JobLock(job_id):
        rec = _read_job(job_id)
        if rec is None or rec.get("status") in _TERMINAL | {"finishing"}:
            return None
        rec.update(fields)
        _write_job(rec)
        return rec


def _claim_finish(job_id: str, reason: str) -> dict[str, Any] | None:
    """First caller wins: sets status finishing and returns the record."""
    with _JobLock(job_id):
        rec = _read_job(job_id)
        if rec is None or rec.get("status") in _TERMINAL | {"finishing"}:
            return None
        rec["status"] = "finishing"
        rec["finish_reason"] = reason
        rec["finish_started_ts"] = time.time()
        _write_job(rec)
        return rec


def _set_final(job_id: str, **fields: Any) -> dict[str, Any]:
    with _JobLock(job_id):
        rec = _read_job(job_id) or {"job_id": job_id}
        rec.update(fields)
        _write_job(rec)
        return rec


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Preflight, bundle, upload, download
# ---------------------------------------------------------------------------


def _repo_rel(path: str) -> Path | None:
    """Resolve a repo-relative (or absolute in-repo) path; None if outside."""
    p = Path(path)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    try:
        rp = p.resolve()
    except OSError:
        return None
    return rp if rp.is_relative_to(_REPO_ROOT) else None


def _preflight(
    job_script: str, files: list[str], local_dir: Path, remote_root: str
) -> dict[str, Any]:
    """Masterless preflight: nothing is rented until this passes.

    Checks: the job script exists and `bash -n` passes; every listed file
    exists inside the repo and is not credential-like; every Python file
    compiles; scripts the job names (*.py, *.sh) that exist in the repo are
    in the bundle; the bundle is under 500 MB; local_dir is under runs/ and
    empty. Returns {ok, errors, bundle_files, py_files, bytes}.
    """
    errors: list[str] = []
    js = _repo_rel(job_script)
    if js is None or not js.is_file():
        errors.append(f"job script {job_script!r} is not a file inside the repo")
    bundle: dict[str, Path] = {}
    for f in [job_script, *files]:
        p = _repo_rel(f)
        if p is None or not p.exists():
            errors.append(f"listed path {f!r} missing or outside the repo")
            continue
        cands = [p] if p.is_file() else [q for q in sorted(p.rglob("*")) if q.is_file()]
        for q in cands:
            rel = q.relative_to(_REPO_ROOT).as_posix()
            if _BUNDLE_EXCLUDE_RE.search(rel):
                continue
            if _SECRET_NAME_RE.search(rel) and not rel.endswith((".py", ".sh", ".md")):
                errors.append(f"refusing credential-like file {rel!r}")
                continue
            if not q.resolve().is_relative_to(_REPO_ROOT):
                errors.append(f"{rel!r} links outside the repo")
                continue
            bundle[rel] = q
    total = sum(q.stat().st_size for q in bundle.values())
    if total > _MAX_BUNDLE_BYTES:
        errors.append(f"bundle is {total / 1e6:.0f} MB, over the 500 MB cap")
    if js is not None and js.is_file():
        try:
            proc = subprocess.run(["bash", "-n", str(js)], capture_output=True, text=True, timeout=30)
            if proc.returncode != 0:
                errors.append(f"bash -n {job_script}: {proc.stderr.strip()[:400]}")
        except (subprocess.TimeoutExpired, OSError) as exc:
            errors.append(f"bash -n failed to run: {exc}")
        # Scripts the job (and the .sh files it sources) name must be bundled.
        prefix = remote_root.rstrip("/") + "/"
        for sh in [r for r in bundle if r.endswith(".sh")]:
            text = bundle[sh].read_text(errors="replace")
            text = re.sub(r"(^|\s)#.*$", "", text, flags=re.MULTILINE)  # comments name old scripts
            for tok in set(re.findall(r"[\w./-]+\.(?:py|sh)\b", text)):
                rel = tok[len(prefix):] if tok.startswith(prefix) else tok
                if rel.startswith("/"):
                    continue
                cand = _REPO_ROOT / rel
                if cand.is_file() and rel not in bundle:
                    errors.append(f"{sh} names {rel!r}, which exists in the repo but is not in files")
    py_files = [r for r in bundle if r.endswith(".py")]
    if py_files:
        pyexe = str(_PREFLIGHT_PY) if _PREFLIGHT_PY.exists() else sys.executable
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, PYTHONPYCACHEPREFIX=td)
            try:
                proc = subprocess.run(
                    [pyexe, "-m", "py_compile", *py_files],
                    capture_output=True, text=True, timeout=300, cwd=str(_REPO_ROOT), env=env,
                )
                if proc.returncode != 0:
                    errors.append(f"py_compile failed: {_tail_lines(proc.stderr + proc.stdout, 12)}")
            except (subprocess.TimeoutExpired, OSError) as exc:
                errors.append(f"py_compile failed to run: {exc}")
    if not local_dir.resolve().is_relative_to(_RUNS_DIR):
        errors.append(f"local_dir {local_dir} is not under {_RUNS_DIR}")
    elif local_dir.exists() and any(local_dir.iterdir()):
        errors.append(f"local_dir {local_dir} exists and is not empty (never overwrite reported results)")
    return {
        "ok": not errors,
        "errors": errors,
        "bundle_files": sorted(bundle),
        "py_files": py_files,
        "bytes": total,
    }


_SELFDESTROY_PY = r'''
"""Generated by tools/vast_mcp.py. Ends this Vast instance from inside.

Reads CONTAINER_ID and CONTAINER_API_KEY (the per-instance key Vast puts in
the container's environment) from PID 1, then asks the Vast API to destroy
the instance; if that is refused, to stop it. Prints status codes only.
"""
import os, sys, json, urllib.request
from datetime import datetime, timezone

def env1():
    d = {}
    try:
        for kv in open("/proc/1/environ", "rb").read().split(b"\0"):
            if b"=" in kv:
                k, v = kv.split(b"=", 1)
                d[k.decode()] = v.decode(errors="replace")
    except OSError:
        pass
    d.update({k: v for k, v in os.environ.items() if k.startswith(("CONTAINER_", "VAST_"))})
    return d

e = env1()
cid = e.get("CONTAINER_ID") or e.get("VAST_CONTAINERLABEL", "").replace("C.", "")
key = e.get("CONTAINER_API_KEY")
reason = sys.argv[1] if len(sys.argv) > 1 else "?"
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
print(f"{now} self-destroy reason={reason} container_id={cid or '-'} key_present={bool(key)}", flush=True)
if not cid or not key:
    sys.exit(2)
base = f"https://console.vast.ai/api/v0/instances/{cid}/"
for method, body in (("DELETE", {}), ("PUT", {"state": "stopped"})):
    for attempt in range(3):
        req = urllib.request.Request(base, data=json.dumps(body).encode(), method=method,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                print(f"{method} -> HTTP {r.status}", flush=True)
                if r.status < 300:
                    sys.exit(0)
        except Exception as exc:  # noqa: BLE001
            print(f"{method} attempt {attempt + 1} failed: {type(exc).__name__} {getattr(exc, 'code', '')}", flush=True)
sys.exit(1)
'''


def _runner_sh(job_id: str, job_script: str, remote_root: str, job_s: int, hard_s: int, grace_s: int) -> str:
    """The on-instance job runner (written into the bundle as .vastjob/runner.sh)."""
    R = shlex.quote(remote_root)
    return f"""#!/bin/bash
# Generated by tools/vast_mcp.py for job {job_id}. Runs on the Vast instance, detached (setsid).
export HOME=/root PATH="/usr/local/bin:/opt/conda/bin:/usr/local/cuda/bin:$PATH" PYTHONUNBUFFERED=1 VAST_JOB_ID={shlex.quote(job_id)}
# The PyTorch 2.13 image uses Ubuntu 24.04's system Python 3.12, which refuses plain `pip install` (PEP 668).
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
J={R}/{_REMOTE_JOB_DIR}
cd {R} || exit 90
mkdir -p "$J"
# Backstop 1: whatever happens to this runner, the machine ends itself at the hard deadline.
setsid bash -c "sleep {int(hard_s)}; python3 $J/selfdestroy.py hard_deadline >> $J/selfdestroy.log 2>&1" </dev/null >/dev/null 2>&1 &
echo $! > "$J/backstop.pid"
date -u +%FT%TZ > "$J/started"
timeout --kill-after=60 {int(job_s)} bash {shlex.quote(job_script)} > "$J/job.log" 2>&1
rc=$?
echo $rc > "$J/exit_code.tmp" && mv "$J/exit_code.tmp" "$J/exit_code"
date -u +%FT%TZ > "$J/ended"
# Backstop 2: the local finisher normally downloads the outputs and destroys the instance within minutes
# of exit_code appearing. If it has not after {int(grace_s)} s, the machine ends itself (outputs not downloaded are lost).
sleep {int(grace_s)}
python3 "$J/selfdestroy.py" after_exit >> "$J/selfdestroy.log" 2>&1
"""


def _build_bundle(job_id: str, bundle_files: list[str], runner: str) -> Path:
    out = LOG_DIR / "bundles" / f"{job_id}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "runner.sh").write_text(runner)
        (Path(td) / "selfdestroy.py").write_text(_SELFDESTROY_PY)
        with tarfile.open(out, "w:gz") as tar:
            for rel in bundle_files:
                tar.add(str(_REPO_ROOT / rel), arcname=rel, recursive=False)
            tar.add(str(Path(td) / "runner.sh"), arcname=f"{_REMOTE_JOB_DIR}/runner.sh")
            tar.add(str(Path(td) / "selfdestroy.py"), arcname=f"{_REMOTE_JOB_DIR}/selfdestroy.py")
    return out


def _ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh", *_ssh_cmd_options(int(port), _default_ssh_key()),
        "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
        f"{SSH_USER}@{host}",
    ]


def _upload_bundle(host: str, port: int, bundle: Path, remote_root: str) -> tuple[int, str]:
    R = shlex.quote(remote_root)
    cmd = _ssh_base(host, port) + [f"mkdir -p {R} && tar xzf - -C {R} && echo UNPACKED"]
    try:
        with bundle.open("rb") as fh:
            proc = subprocess.run(cmd, stdin=fh, capture_output=True, text=True, timeout=1200)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return -1, f"upload failed: {exc}"
    ok = proc.returncode == 0 and "UNPACKED" in proc.stdout
    return (0 if ok else (proc.returncode or 1)), _redact((proc.stdout + proc.stderr)[-600:])


def _pull_path(
    host: str, port: int, remote: str, local_dir: Path, excludes: list[str], rename: str | None = None
) -> dict[str, Any]:
    """Download one remote file or folder (tar over ssh) into local_dir.

    The archive is extracted with tarfile's "data" filter: remote content is
    untrusted (no absolute paths, no links out, no device files).
    """
    parent, base = os.path.dirname(remote.rstrip("/")) or "/", os.path.basename(remote.rstrip("/"))
    excl = " ".join(f"--exclude={shlex.quote(e)}" for e in excludes)
    cmd = _ssh_base(host, port) + [
        f"test -e {shlex.quote(remote)} || exit 44; cd {shlex.quote(parent)} && tar cf - {excl} {shlex.quote(base)}"
    ]
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp = local_dir / f".pull_{base}.tar"
    try:
        with tmp.open("wb") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, timeout=_PULL_TIMEOUT_S)
        if proc.returncode == 44:
            return {"remote": remote, "status": "missing"}
        if proc.returncode != 0:
            return {"remote": remote, "status": "error", "rc": proc.returncode,
                    "stderr": _redact(proc.stderr.decode(errors="replace")[-300:])}
        with tarfile.open(tmp) as tar:
            tar.extractall(local_dir, filter="data")
        if rename and (local_dir / base).exists() and not (local_dir / rename).exists():
            (local_dir / base).rename(local_dir / rename)
        return {"remote": remote, "status": "ok", "bytes": tmp.stat().st_size}
    except (subprocess.TimeoutExpired, OSError, tarfile.TarError) as exc:
        return {"remote": remote, "status": "error", "error": _redact(str(exc))[:300]}
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _remote_abs(path: str, remote_root: str) -> str:
    return path if path.startswith("/") else f"{remote_root.rstrip('/')}/{path}"


def _pull_outputs(rec: dict[str, Any]) -> list[dict[str, Any]]:
    host, port = rec.get("ssh_host"), rec.get("ssh_port")
    if not host or not port:
        return []
    local = Path(rec["local_dir"])
    res = [_pull_path(host, port, f"{rec['remote_root'].rstrip('/')}/{_REMOTE_JOB_DIR}", local,
                      ["runner.sh", "selfdestroy.py", "*.pid"], rename="vast_job")]
    for r in rec.get("remote_outputs", []):
        res.append(_pull_path(host, port, _remote_abs(r, rec["remote_root"]), local, rec.get("pull_excludes", ["*.pt"])))
    return res


# ---------------------------------------------------------------------------
# Finishing a job: pull outputs, destroy, confirm, record
# ---------------------------------------------------------------------------


def _finish(job_id: str, reason: str, rc: int | None = None, pull: bool = True) -> dict[str, Any] | None:
    rec = _claim_finish(job_id, reason)
    if rec is None:
        return None
    cid = rec.get("contract_id")
    _provision_event(cid, "job_finishing", f"job={job_id} reason={reason} rc={rc}")
    pulled: list[dict[str, Any]] = []
    if pull and rec.get("launched_ts"):
        try:
            pulled = _pull_outputs(rec)
            if any(p.get("status") == "error" for p in pulled):
                time.sleep(30)
                pulled = _pull_outputs(rec)
        except Exception as exc:  # noqa: BLE001 — billing must stop regardless
            pulled = [{"status": "error", "error": _redact(str(exc))[:300]}]
    destroyed = True
    if cid:
        destroyed = _destroy_confirmed(int(cid))
        _kill_watchdog_pid(rec.get("watchdog_pid"), cid)
        _cancel_ttl_watchdog(int(cid))
        _clear_active_instance(int(cid))
    ended = time.time()
    hours = (ended - rec["created_ts"]) / 3600 if rec.get("created_ts") else 0.0
    paused_h = (float(rec.get("paused_total_s") or 0.0)
                + (ended - float(rec["paused_since"]) if rec.get("paused_since") else 0.0)) / 3600
    cost = round((rec.get("dph") or 0) * max(0.0, hours - paused_h), 3)  # paused: only the disk is billed (cents)
    status = "succeeded" if rc == 0 else "failed"
    key = "job:" + rec["job_script"]
    if status == "succeeded":
        _reset_failures(key)
        failures = 0
    else:
        failures = _bump_failure(key)
    summary = {
        "job_id": job_id,
        "job_script": rec["job_script"],
        "status": status,
        "exit_code": rc,
        "finish_reason": reason,
        "error": rec.get("error"),
        "gpu_name": rec.get("gpu_name"),
        "offer_id": rec.get("offer_id"),
        "contract_id": cid,
        "image": rec.get("image"),
        "dph": rec.get("dph"),
        "created": _iso(rec.get("created_ts")),
        "launched": _iso(rec.get("launched_ts")),
        "ended": _iso(ended),
        "instance_hours": round(hours, 3),
        "paused_hours": round(paused_h, 3),
        "relaunches": rec.get("relaunches", 0),
        "relaunch_log": rec.get("relaunch_log"),
        "est_cost_usd": cost,
        "max_usd": rec.get("max_usd"),
        "max_hours": rec.get("max_hours"),
        "destroy_confirmed": destroyed,
        "pulled": pulled,
    }
    if rec.get("launched_ts"):
        try:
            local = Path(rec["local_dir"])
            local.mkdir(parents=True, exist_ok=True)
            (local / "vast_job.json").write_text(json.dumps(summary, indent=1) + "\n")
        except OSError:
            pass
    _provision_event(
        cid, "job_finished",
        f"job={job_id} status={status} rc={rc} reason={reason} cost~${cost} destroyed={destroyed}",
    )
    return _set_final(
        job_id, status=status, rc=rc, ended_ts=ended, pulled=pulled, destroy_confirmed=destroyed,
        est_cost_usd=cost, consecutive_failures=failures,
    )


def _iso(ts: Any) -> str | None:
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return None


def _probe_job(rec: dict[str, Any]) -> tuple[int | None, bool, bool | None]:
    """(exit code if the job ended, whether ssh answered, whether the runner process is alive: None if unknown).
    No exit code and no runner = the machine restarted under the job (an interruptible machine that was paused)."""
    jd = f"{rec['remote_root'].rstrip('/')}/{_REMOTE_JOB_DIR}"
    cmd = _ssh_base(rec["ssh_host"], rec["ssh_port"]) + [
        f"cat {shlex.quote(jd)}/exit_code 2>/dev/null || {{ command -v ps >/dev/null || {{ echo NOEXIT_UNKNOWN; exit 0; }}; "
        f"ps -eo args | grep -q '[.]vastjob/runner[.]sh' && echo NOEXIT_RUNNING || echo NOEXIT_NORUNNER; }}"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None, False, None
    out = proc.stdout.strip()
    if proc.returncode != 0 and not out:
        return None, False, None
    if "NOEXIT" in out:
        return None, True, (True if "NOEXIT_RUNNING" in out else False if "NOEXIT_NORUNNER" in out else None)
    m = re.search(r"^(-?\d+)\s*$", out, re.MULTILINE)
    return (int(m.group(1)) if m else None), True, None


def _probe_exit_code(rec: dict[str, Any]) -> tuple[int | None, bool]:
    """(exit code if the job ended, whether ssh answered)."""
    code, reachable, _ = _probe_job(rec)
    return code, reachable


def _rearm_watchdog(job_id: str, rec: dict[str, Any], ttl_s: float) -> dict[str, Any]:
    """Replace the local deadman of this job's machine by one that fires in ttl_s (deadlines moved by a pause)."""
    cid = int(rec["contract_id"])
    _kill_watchdog_pid(rec.get("watchdog_pid"), cid)
    _cancel_ttl_watchdog(cid)
    pid = _spawn_ttl_watchdog(cid, int(max(600, ttl_s)))
    return _update_job(job_id, watchdog_pid=pid) or rec


def _relaunch(job_id: str, why: str) -> bool:
    """Start the job's runner again on the same machine (it restarted under the job). The job script resumes from its
    own saved state. The job keeps the time it had left (time limit minus the time it already ran). True if started."""
    rec = _read_job(job_id)
    if rec is None or rec.get("status") in _TERMINAL | {"finishing"}:
        return False
    cid, host, port = rec.get("contract_id"), rec["ssh_host"], int(rec["ssh_port"])
    n = int(rec.get("relaunches") or 0)
    if n >= _MAX_RELAUNCH:
        _finish(job_id, f"instance gone for this run: interrupted {n} times, no more restarts on this machine", None)
        return False
    now = time.time()
    used = float(rec.get("job_used_s") or 0.0) + max(0.0, now - float(rec.get("run_start_ts") or rec["launched_ts"]))
    hard_s = int(rec["hard_deadline_ts"] - now)
    job_s = int(min(float(rec.get("job_timeout_s") or rec["max_hours"] * 3600) - used, hard_s - _PULL_MARGIN_S))
    if job_s < 900:
        _finish(job_id, f"instance gone for this run: interrupted with only {job_s}s of job time left", None)
        return False
    runner = _runner_sh(job_id, rec["job_script"], rec["remote_root"], job_s, hard_s + 300,
                        min(_REMOTE_GRACE_S, max(600, hard_s - job_s)))
    R = shlex.quote(rec["remote_root"])
    jd = f"{R}/{_REMOTE_JOB_DIR}"
    try:
        proc = subprocess.run(_ssh_base(host, port) + [
            f"cat > {jd}/runner.sh.new && mv {jd}/runner.sh.new {jd}/runner.sh && echo WROTE"],
            input=runner, capture_output=True, text=True, timeout=120)
        wrote = "WROTE" in proc.stdout
    except (subprocess.TimeoutExpired, OSError):
        wrote = False
    if not wrote:
        _provision_event(cid, "relaunch_write_failed", f"job={job_id} (tried again at the next poll)")
        return False
    hook = rec.get("relaunch_cmd")
    pre = f"({hook}) >> {jd}/relaunch.log 2>&1; " if hook else ""
    why_ = re.sub(r"[^A-Za-z0-9 .,()-]", "", why)
    launch = (f"cd {R} && echo \"$(date -u +%FT%TZ) relaunch {n + 1}: {why_}\" >> {jd}/relaunch.log; "
              f"{pre}rm -f {jd}/exit_code {jd}/started && "
              f"setsid nohup bash {jd}/runner.sh > /dev/null 2>&1 < /dev/null & echo LAUNCHED")
    res = _ssh_exec(host, port, launch, 120, f"{job_id}_relaunch{n + 1}")
    if "LAUNCHED" not in res["stdout"]:
        _provision_event(cid, "relaunch_failed", f"job={job_id} {res['stderr'][-200:]}")
        return False
    time.sleep(8)
    _, out = _ssh_quick(host, port, f"test -f {jd}/started && echo RUNNER_OK", 45, check_fatal=False)
    if "RUNNER_OK" not in out:
        _provision_event(cid, "relaunch_not_started", f"job={job_id}")
        return False
    log_ = list(rec.get("relaunch_log") or []) + [dict(t=_iso(now), why=why, job_s=job_s, used_s=int(used))]
    _update_job(job_id, relaunches=n + 1, job_used_s=used, run_start_ts=time.time(), relaunch_log=log_)
    _provision_event(cid, "job_relaunched", f"job={job_id} n={n + 1} why={why} job_s={job_s}")
    return True


def _begin_pause(job_id: str, rec: dict[str, Any], now: float, row: dict[str, Any]) -> None:
    """An interruptible machine stopped under the job: note it, keep the deadman from firing during the wait, and ask
    Vast to start it again (it starts when the bid wins again)."""
    status = str(row.get("actual_status") or row.get("cur_state") or "?")
    rec = _update_job(job_id, paused_since=now, pauses=int(rec.get("pauses") or 0) + 1, pause_status=status,
                      last_start_try=now)
    if rec is None:
        return
    _provision_event(rec.get("contract_id"), "job_paused", f"job={job_id} vast_status={status} (interrupted)")
    _rearm_watchdog(job_id, rec, rec["hard_deadline_ts"] - now + _OUTBID_WAIT_S + 900)
    try:
        _run_vast("start", "instance", str(rec["contract_id"]), "--raw", timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _paused_step(job_id: str, rec: dict[str, Any], now: float) -> bool:
    """One finisher poll while the machine is paused. True when the job is finished (or gone)."""
    cid = int(rec["contract_id"])
    stt, row = _instance_state(cid)
    if stt == "gone":
        _finish(job_id, "instance gone (destroyed while interrupted)", None, pull=False)
        return True
    if stt == "running":
        host = str(row.get("ssh_host") or rec["ssh_host"])
        port = int(row.get("ssh_port") or rec["ssh_port"])
        if not _ssh_auth_ready(host, port):
            return False
        ps_ = float(rec["paused_since"])
        d = now - ps_
        # the pause ends here, once: deadlines move by its length, and the job time used is counted up to its start
        rec = _update_job(job_id, ssh_host=host, ssh_port=port, hard_deadline_ts=rec["hard_deadline_ts"] + d,
                          finisher_deadline_ts=rec["finisher_deadline_ts"] + d,
                          paused_total_s=float(rec.get("paused_total_s") or 0.0) + d, paused_since=None,
                          job_used_s=float(rec.get("job_used_s") or 0.0)
                          + max(0.0, ps_ - float(rec.get("run_start_ts") or rec["launched_ts"])),
                          run_start_ts=now)
        if rec is None:
            return True
        _provision_event(cid, "job_unpaused", f"job={job_id} after {d / 60:.0f} min")
        rec = _rearm_watchdog(job_id, rec, rec["hard_deadline_ts"] - time.time() + 300)
        code, reachable, runner = _probe_job(rec)
        if code is not None:
            _finish(job_id, "exit_code", code)
            return True
        if runner is not False:  # still running (a listing hiccup), or unknown: the normal loop looks again
            return False
        _relaunch(job_id, f"machine ran again after {d / 60:.0f} min interrupted")  # if it fails, the loop retries
        rec2 = _read_job(job_id) or {}
        return rec2.get("status") in _TERMINAL | {"finishing"}
    if now - float(rec["paused_since"]) > _OUTBID_WAIT_S:
        _finish(job_id, f"instance gone for this run: interrupted (outbid) and not running again within "
                        f"{_OUTBID_WAIT_S // 60} min", None, pull=False)
        return True
    if now - float(rec.get("last_start_try") or 0) > _START_RETRY_S:
        _update_job(job_id, last_start_try=now)
        try:
            _run_vast("start", "instance", str(cid), "--raw", timeout=60)
        except (subprocess.TimeoutExpired, OSError):
            pass
    return False


def _finisher_main(job_id: str) -> int:
    """Detached loop started by run_job; ends only when the job is finished.

    Ends the job (pull, destroy, confirm) on the first of: the exit-code file
    appears; the deadline (lifetime cap minus a minute) passes; ssh is
    unreachable for 20 minutes while the job runs; setup never launches the
    job within 40 minutes; Vast lists the instance as gone; the worker
    reports a setup failure.
    Interruptible machines (2026-12-09): a machine Vast stops under the job is waited for (up to _OUTBID_WAIT_S),
    and when it runs again the runner is started again (_relaunch); so is a runner that vanished (machine restarted).
    """
    unreachable_since: float | None = None
    norunner = 0
    n = 0
    rec = _read_job(job_id)
    cid = rec.get("contract_id") if rec else None
    _provision_event(cid, "finisher_started", f"job={job_id} pid={os.getpid()}")
    try:
        while True:
            rec = _read_job(job_id)
            if rec is None:
                return 2
            if rec.get("status") in _TERMINAL | {"finishing"}:
                return 0
            now = time.time()
            if rec.get("phase") == "setup_failed":
                _finish(job_id, "setup_failed: " + str(rec.get("error", ""))[:200], None, pull=False)
                return 0
            bid = bool(rec.get("interruptible")) and bool(rec.get("contract_id"))
            if bid and rec.get("paused_since"):
                if _paused_step(job_id, rec, now):
                    return 0
                unreachable_since, norunner = None, 0
                n += 1
                time.sleep(_FINISH_POLL_S)
                continue
            if rec.get("finisher_deadline_ts") and now >= rec["finisher_deadline_ts"]:
                _finish(job_id, "deadline (max_hours or max_usd reached)", None)
                return 0
            if rec.get("launched_ts"):
                code, reachable, runner = _probe_job(rec)
                if code is not None:
                    _finish(job_id, "exit_code", code)
                    return 0
                if reachable:
                    unreachable_since = None
                    norunner = norunner + 1 if runner is False else 0
                    if norunner >= 2:  # twice in a row: not a race with the runner's own start or end
                        norunner = 0
                        if bid:
                            _relaunch(job_id, "runner gone without an exit code (machine restarted)")
                        else:
                            _finish(job_id, "runner vanished (no exit code, no runner process)", None)
                            return 0
                else:
                    unreachable_since = unreachable_since or now
                    if bid:  # unreachable: was it paused? (look now, not at the 5th poll)
                        stt, row = _instance_state(int(rec["contract_id"]))
                        if stt == "paused":
                            _begin_pause(job_id, rec, now, row)
                            n += 1
                            time.sleep(_FINISH_POLL_S)
                            continue
                        if stt == "gone":
                            _finish(job_id, "instance gone (Vast lists it dead or absent)", None, pull=False)
                            return 0
                    if now - unreachable_since > _UNREACHABLE_MAX_S:
                        _finish(job_id, "ssh unreachable", None)
                        return 0
            elif rec.get("ready_ts") and now - rec["ready_ts"] > _SETUP_STALL_S:
                _finish(job_id, "setup stalled (job never launched)", None, pull=False)
                return 0
            if n % 5 == 0 and rec.get("contract_id"):
                if bid:
                    stt, row = _instance_state(int(rec["contract_id"]))
                    if stt == "gone":
                        _finish(job_id, "instance gone (Vast lists it dead or absent)", None, pull=False)
                        return 0
                    if stt == "paused" and rec.get("launched_ts"):
                        _begin_pause(job_id, rec, now, row)
                elif _instance_alive(int(rec["contract_id"])) is False:
                    _finish(job_id, "instance gone (Vast lists it dead or absent)", None, pull=False)
                    return 0
            n += 1
            time.sleep(_FINISH_POLL_S)
    except Exception as exc:  # noqa: BLE001 — never leave the machine billing
        rec = _read_job(job_id) or {}
        if rec.get("contract_id"):
            _destroy(int(rec["contract_id"]))
        _provision_event(rec.get("contract_id"), "finisher_exception_destroyed",
                         f"job={job_id} {type(exc).__name__}: {exc}")
        try:
            _set_final(job_id, status="failed", error=f"finisher crashed: {exc}"[:300], ended_ts=time.time())
        except OSError:
            pass
        return 1


def _spawn_finisher(job_id: str) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = (LOG_DIR / f"finisher_{job_id}.log").open("a")
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--finish", job_id],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
        cwd=str(_REPO_ROOT), env=dict(os.environ, VAST_AI_BIN=VAST_BIN),
    )
    log.close()
    return proc.pid


# ---------------------------------------------------------------------------
# Job loop: run_job / poll_job / stop_job / diagnose_failure
# ---------------------------------------------------------------------------

_SETUP_REMOTE_SH = r"""
export HOME=/root PATH="/usr/local/bin:/opt/conda/bin:/usr/local/cuda/bin:$PATH" PIP_BREAK_SYSTEM_PACKAGES=1
echo "setup: gpu $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || exit 3
echo "setup: python $(date -u +%FT%TZ)"
python3 -c "import sys; print(sys.version.split()[0])"
if python3 -c "import torch" 2>/dev/null; then
  python3 -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu_ok', ok); sys.exit(0 if ok else 4)" || exit 4
else
  echo "setup: no torch in the image (the job script must install it)"
fi
df -h / | tail -1
command -v tar >/dev/null || exit 5
echo SETUP_OK
"""


def _job_worker(job_id: str) -> None:
    """Background thread: provision -> finisher -> setup -> upload -> launch."""
    rec = _read_job(job_id)
    assert rec is not None

    def fail(msg: str) -> None:
        if _update_job(job_id, phase="setup_failed", error=_redact(msg)[:600]) is not None:
            _finish(job_id, "setup_failed: " + _redact(msg)[:200], None, pull=False)

    try:
        if rec.get("contract_id") is None:
            _update_job(job_id, phase="provision")
            prov = provision_gpu_instance(
                int(rec["offer_id"]),
                disk_gb=rec["disk_gb"],
                image=rec["image"],
                ttl_minutes=int(rec["lifetime_cap_s"] / 60),
                max_usd=rec["max_usd"],
                boot_max_s=rec.get("boot_max_s"),
                fallback_offer_ids=rec.get("fallback_offer_ids"),
                label=f"masterless:{job_id}",
                force=rec.get("force", False),
            )
            if prov.get("status") != "ready":
                _set_final(job_id, status="failed", phase="provision_failed", ended_ts=time.time(),
                           error=_redact(str(prov.get("error") or prov.get("status")))[:600],
                           provision=prov, est_cost_usd=0.0)
                return
            created = float(prov["created_ts"])
            deadline = created + prov["boot_seconds"] + prov["lifetime_minutes"] * 60
            rec = _update_job(
                job_id, contract_id=prov["contract_id"], ssh_host=prov["ssh_host"],
                ssh_port=prov["ssh_port"], dph=prov["dph"], created_ts=created, ready_ts=time.time(),
                watchdog_pid=prov["watchdog_pid"], hard_deadline_ts=deadline,
                finisher_deadline_ts=deadline - 600, attempts=prov.get("attempts"),
            )
            if rec is None:
                return
        else:
            rec = _update_job(job_id, ready_ts=time.time())
            if rec is None:
                return
        try:
            inst = _vast_json("show", "instance", str(rec["contract_id"]), "--raw", timeout=30)
            rec = _update_job(job_id, gpu_name=inst.get("gpu_name")) or rec
        except (RuntimeError, ValueError, TypeError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
        rec = _update_job(job_id, finisher_pid=_spawn_finisher(job_id))
        if rec is None:
            return
        host, port = rec["ssh_host"], int(rec["ssh_port"])

        _update_job(job_id, phase="setup")
        res = _ssh_exec(host, port, _SETUP_REMOTE_SH, 300, f"{job_id}_setup")
        if res["exit_code"] != 0 or "SETUP_OK" not in res["stdout"]:
            return fail(f"setup rc={res['exit_code']}: {(res['stdout'] + res['stderr'])[-400:]}")
        _update_job(job_id, setup_tail=res["stdout"][-800:])

        if _update_job(job_id, phase="upload") is None:
            return
        now = time.time()
        hard_s = int(rec["hard_deadline_ts"] - now)
        job_s = int(min(rec["max_hours"] * 3600, hard_s - _PULL_MARGIN_S))
        if job_s < 300:
            return fail(f"only {job_s}s left for the job inside the lifetime cap")
        runner = _runner_sh(job_id, rec["job_script"], rec["remote_root"], job_s, hard_s + 300,
                            min(_REMOTE_GRACE_S, max(600, hard_s - job_s)))
        bundle = _build_bundle(job_id, rec["bundle_files"], runner)
        rc, tail = _upload_bundle(host, port, bundle, rec["remote_root"])
        if rc != 0:
            return fail(f"upload rc={rc}: {tail}")

        if _update_job(job_id, phase="launch", job_timeout_s=job_s) is None:
            return
        # setsid detaches the runner before sshd tears the channel down; plain
        # nohup lost that race 3 times out of 3 in SwitchNet.
        jd = f"{shlex.quote(rec['remote_root'])}/{_REMOTE_JOB_DIR}"
        launch = (
            f"cd {shlex.quote(rec['remote_root'])} && rm -f {jd}/exit_code {jd}/started && "
            f"setsid nohup bash {jd}/runner.sh > /dev/null 2>&1 < /dev/null & echo LAUNCHED"
        )
        res = _ssh_exec(host, port, launch, 60, f"{job_id}_launch")
        if "LAUNCHED" not in res["stdout"]:
            return fail(f"launch failed: {res['stderr'][-400:]}")
        time.sleep(8)
        rc2, out = _ssh_quick(host, port, f"test -f {jd}/started && echo RUNNER_OK", 45, check_fatal=False)
        if "RUNNER_OK" not in out:
            return fail("runner did not start (no .vastjob/started 8 s after launch)")
        tl = time.time()
        _update_job(job_id, status="running", phase="job", launched_ts=tl, run_start_ts=tl)
    except Exception as exc:  # noqa: BLE001 — worker boundary
        fail(f"{type(exc).__name__}: {exc}")


_FAILURE_CORPUS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cuda_oom", ("cuda out of memory", "outofmemoryerror", "oom when allocating")),
    ("disk_full", ("no space left on device",)),
    ("pip_install", ("no matching distribution", "could not find a version", "resolutionimpossible",
                     "error: pip's dependency resolver")),
    ("hf_download", ("huggingface_hub.errors", "hfhubhttperror", "repositorynotfounderror",
                     "connection to huggingface.co", "max retries exceeded with url", "readtimeout")),
    ("cudnn_mismatch", ("cudnn_status", "cudnn error", "could not load library libcudnn")),
    ("illegal_memory_access", ("illegal memory access",)),
    ("device_assert", ("device-side assert", "device assert")),
    ("segfault", ("sigsegv", "segmentation fault")),
    ("driver_xid", ("nvrm: xid", "xid 79", "xid 48", "xid 13", "fallen off the bus")),
    ("cuda_driver", ("cuda driver version is insufficient", "cudaerrorsystemdrivermismatch",
                     "no cuda-capable device")),
    ("vllm_engine", ("enginecore", "engine core initialization failed", "vllm.engine")),
    ("gate_failed", ("gate", "failed")),
    ("python_error", ("traceback (most recent call last", "modulenotfounderror", "importerror", "syntaxerror")),
)

_NEXT_ACTION = {
    "cuda_oom": "lower the batch (questions/answers) or vLLM gpu_memory_utilization, or pick a bigger GPU; do not retry identically",
    "disk_full": "raise disk_gb (model weights, pip cache, saved .pt files) and re-run",
    "pip_install": "a pinned version is missing for this Python/CUDA; check the image's Python version against the pin list",
    "hf_download": "host could not reach Hugging Face; re-run on a different host/country (exclude it in search_gpus)",
    "cudnn_mismatch": "the job's conv_ok() cuDNN repair failed; check torch's nvidia-cudnn requirement against the image",
    "illegal_memory_access": "reproduce locally on CPU first, then a short GPU smoke run",
    "device_assert": "find the assert source; usually a bad index or shape",
    "segfault": "native crash: check versions (vllm/fla/torch) against the pinned list",
    "driver_xid": "host/driver fault: re-run on a DIFFERENT host; note the Xid code",
    "cuda_driver": "host driver too old for CUDA 13: search_gpus min_cuda filter must be >= 13.0",
    "vllm_engine": "vLLM failed to start: read the job log above the error (memory, version, flash-attn backend)",
    "gate_failed": "the job's own gate stopped it: read the gate output files in the pulled folder",
    "python_error": "read the traceback in the pulled log; fix locally, smoke test on CPU, then re-run",
    "timeout": "job hit max_hours or the dollar cap: inspect progress in the log; raise the cap only with the owner",
    "unknown": "no known pattern matched: read the pulled logs before deciding",
}


def _classify(local_dir: str | None, rc: Any) -> dict[str, Any]:
    """Deterministic failure classification over pulled log files."""
    if not local_dir or not Path(local_dir).is_dir():
        return {"category": "unknown", "confidence": "none", "matched": [],
                "next_action": _NEXT_ACTION["unknown"], "note": "nothing was pulled (job never launched?)"}
    ev = Path(local_dir)
    if rc in (124, 137):
        return {"category": "timeout", "confidence": "high", "matched": [f"exit code {rc}"],
                "next_action": _NEXT_ACTION["timeout"], "local_dir": local_dir}
    logs = sorted(ev.rglob("*.log"), key=lambda p: (p.name != "job.log", str(p)))
    for lg in logs:
        try:
            tail = lg.read_text(errors="replace")[-6000:].lower()
        except OSError:
            continue
        for category, patterns in _FAILURE_CORPUS:
            if category == "gate_failed":
                if re.search(r"gate[^\n]*fail", tail):
                    m = re.search(r"[^\n]*gate[^\n]*fail[^\n]*", tail)
                    return {"category": category, "confidence": "medium", "matched": [m.group(0)[:200]] if m else [],
                            "file": str(lg), "next_action": _NEXT_ACTION[category], "local_dir": local_dir}
                continue
            for pat in patterns:
                if pat in tail:
                    idx = tail.find(pat)
                    return {
                        "category": category,
                        "confidence": "high" if lg.name == "job.log" else "medium",
                        "matched": tail[max(0, idx - 200): idx + 200].splitlines()[-4:],
                        "file": str(lg),
                        "next_action": _NEXT_ACTION.get(category, _NEXT_ACTION["unknown"]),
                        "local_dir": local_dir,
                    }
    return {"category": "unknown", "confidence": "low", "matched": [],
            "next_action": _NEXT_ACTION["unknown"], "local_dir": local_dir}


@mcp.tool()
def run_job(
    job_script: str,
    files: list[str],
    remote_outputs: list[str],
    offer_id: int | None = None,
    fallback_offer_ids: list[int] | None = None,
    contract_id: int | None = None,
    max_hours: float = 3.0,
    max_usd: float = DEFAULT_MAX_USD,
    local_dir: str | None = None,
    disk_gb: int = DEFAULT_DISK_GB,
    image: str = DEFAULT_IMAGE,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    pull_excludes: list[str] | None = None,
    boot_max_s: int | None = None,
    force: bool = False,
    relaunch_cmd: str | None = None,
) -> dict[str, Any]:
    """Run one masterless GPU job on Vast.ai, end to end. COSTS MONEY.

    Returns a handle at once; the work runs in the background:
      preflight (here, before anything is rented) -> rent offer_id (or the
      fallbacks) -> start the finisher -> setup check (GPU, torch sees CUDA)
      -> upload a tar of `files` (repo-relative) into remote_root -> launch
      `bash job_script` detached under `timeout` -> the finisher waits for
      the exit-code file, downloads remote_outputs and the runner's log
      into runs/<local_dir>/, destroys the instance and confirms it is gone.

    Args:
      job_script: repo-relative bash script, run from remote_root (default
        /content/ml, the Colab layout, so Colab job scripts run unchanged).
        It installs its own pinned pip packages and writes its outputs.
      files: repo-relative files/folders to upload (the job script is added).
        Every *.py/*.sh the job's .sh files name must be listed.
      remote_outputs: what to download when the job ends: a tarball or a
        folder, absolute or relative to remote_root (e.g.
        "/content/W2E.tar.gz" or "runs/s2/W2e"). *.pt files are skipped
        (pull_excludes).
      max_hours: the job is killed (exit 124) after this many hours.
      max_usd: dollar cap for the whole instance lifetime (default $5). The
        lifetime is min(max_hours + 50 min of margins, max_usd / price);
        refused up front if max_usd cannot cover max_hours at the offer's price.
      local_dir: under runs/ (default runs/vast/<job_id>); must be empty.
      contract_id: reuse an instance from provision_gpu_instance instead of
        renting (it is destroyed at the end all the same).
      force: overrides the two-failure rule; only with the owner's approval.
      relaunch_cmd: interruptible (bid) rentals only: a shell command run in remote_root before the runner is started
        again on a machine that was paused (outbid) and runs again (e.g. keep the first try's logs).

    Poll with poll_job every few minutes; the finisher ends the machine
    whether or not anyone polls.
    """
    if (offer_id is None) == (contract_id is None):
        return {"status": "error", "error": "give exactly one of offer_id or contract_id"}
    if not remote_outputs:
        return {"status": "error", "error": "remote_outputs is empty: say what to download"}
    if max_usd <= 0 or max_hours <= 0:
        return {"status": "error", "error": "max_usd and max_hours must be positive"}
    js_rel = _repo_rel(job_script)
    job_rel = js_rel.relative_to(_REPO_ROOT).as_posix() if js_rel else job_script
    refusal = _two_failure_refusal("job:" + job_rel, force)
    if refusal:
        return refusal
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = f"{re.sub(r'[^A-Za-z0-9]', '', Path(job_rel).stem)[:24]}_{stamp}"
    ldir = (_RUNS_DIR / (local_dir or f"vast/{job_id}")).resolve()
    pf = _preflight(job_rel, list(files), ldir, remote_root)
    if not pf["ok"]:
        return {"status": "preflight_failed", "errors": pf["errors"]}

    margins_h = (_SETUP_MARGIN_S + _PULL_MARGIN_S) / 3600
    lifetime_cap_s = int((max_hours + margins_h) * 3600)
    dph = None
    if offer_id is not None:
        offer = _offer_by_id(int(offer_id), disk_gb)
        if offer is None:
            return {"status": "refused_offer_gone", "error": f"offer {offer_id} is no longer listed; search again"}
        dph = _listing_dph(int(offer_id), offer)
    else:
        try:
            inst = _vast_json("show", "instance", str(contract_id), "--raw", timeout=30)
            dph = float(inst.get("dph_total") or 0)
            host, port = inst.get("ssh_host"), int(inst.get("ssh_port"))
        except (RuntimeError, ValueError, TypeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            return {"status": "error", "error": f"contract not reachable via vastai: {_redact(str(exc))[:300]}"}
    if dph and dph * (max_hours + margins_h) > max_usd:
        return {
            "status": "refused_over_budget",
            "error": (
                f"at ${dph:.3f}/h, {max_hours} h of job plus {margins_h * 60:.0f} min of margins costs "
                f"${dph * (max_hours + margins_h):.2f} > max_usd ${max_usd}. Lower max_hours or raise "
                "max_usd (the owner decides the cap)."
            ),
        }

    rec: dict[str, Any] = {
        "job_id": job_id,
        "job_script": job_rel,
        "bundle_files": pf["bundle_files"],
        "bundle_bytes": pf["bytes"],
        "remote_root": remote_root,
        "remote_outputs": list(remote_outputs),
        "pull_excludes": ["*.pt"] if pull_excludes is None else list(pull_excludes),
        "local_dir": str(ldir),
        "max_hours": float(max_hours),
        "max_usd": float(max_usd),
        "lifetime_cap_s": lifetime_cap_s,
        "offer_id": offer_id,
        "fallback_offer_ids": fallback_offer_ids,
        "disk_gb": int(disk_gb),
        "image": image,
        "boot_max_s": boot_max_s,
        "force": bool(force),
        "interruptible": offer_id is not None and any(
            int(o) in BID_PRICES for o in [offer_id, *(fallback_offer_ids or [])]),
        "relaunch_cmd": relaunch_cmd,
        "dph": dph,
        "status": "launching",
        "phase": "queued",
        "started_ts": time.time(),
        "rc": None,
    }
    if contract_id is not None:
        # Reused instance: its lifetime counts from now; the watchdog this
        # server armed (if any) stays as the outer backstop.
        created = time.time()
        cap = min(lifetime_cap_s, max_usd / dph * 3600) if dph else lifetime_cap_s
        rec.update(contract_id=int(contract_id), ssh_host=host, ssh_port=port, created_ts=created,
                   hard_deadline_ts=created + cap, finisher_deadline_ts=created + cap - 600,
                   watchdog_pid=_spawn_ttl_watchdog(int(contract_id), int(cap)))
    _write_job(rec)
    threading.Thread(target=_job_worker, args=(job_id,), daemon=True).start()
    return {
        "status": "launched",
        "job_id": job_id,
        "local_dir": str(ldir),
        "bundle_files": len(pf["bundle_files"]),
        "dph": dph,
        "lifetime_cap_hours": round(lifetime_cap_s / 3600, 2),
        "poll_hint": "poll_job(job_id) every few minutes; the finisher ends the instance by itself",
    }


@mcp.tool()
def poll_job(job_id: str, tail_lines: int = 40) -> dict[str, Any]:
    """Cheap poll of a run_job handle: phase, cost so far, job log tail.

    While running: one small ssh read of the job log. Restarts the finisher
    if its process died (it is safe to start twice). When finished: status,
    exit code, where the outputs landed, and whether the destroy was confirmed.
    """
    rec = _read_job(job_id)
    if rec is None:
        known = sorted(p.stem for p in _JOBS_DIR.glob("*.json"))[-20:]
        return {"status": "error", "error": "unknown job_id", "known_jobs": known}
    now = time.time()
    view: dict[str, Any] = {
        "job_id": job_id,
        "status": rec.get("status"),
        "phase": rec.get("phase"),
        "contract_id": rec.get("contract_id"),
        "gpu_name": rec.get("gpu_name"),
        "dph": rec.get("dph"),
        "elapsed_min": round((now - rec["started_ts"]) / 60, 1),
    }
    if rec.get("created_ts") and rec.get("status") not in _TERMINAL:
        view["est_cost_usd"] = round((rec.get("dph") or 0) * (now - rec["created_ts"]) / 3600, 3)
        view["deadline_in_min"] = round((rec.get("finisher_deadline_ts", now) - now) / 60, 1)
    if rec.get("status") in _TERMINAL:
        ldir = rec.get("local_dir")
        tail = ""
        jl = Path(ldir, "vast_job", "job.log") if ldir else None
        if jl and jl.is_file():
            tail = _tail_lines(jl.read_text(errors="replace"), tail_lines)
        view.update(
            rc=rec.get("rc"), finish_reason=rec.get("finish_reason"), error=rec.get("error"),
            local_dir=ldir, pulled=rec.get("pulled"), destroy_confirmed=rec.get("destroy_confirmed"),
            est_cost_usd=rec.get("est_cost_usd"), consecutive_failures=rec.get("consecutive_failures", 0),
            job_log_tail=_redact(tail[-2500:]),
            next_hint=("diagnose_failure for a classified verdict; " if rec.get("status") == "failed" else "")
            + "then list_active_instances must show count 0",
        )
        return view
    if rec.get("contract_id") and rec.get("phase") not in ("provision", "queued"):
        if not _pid_alive(rec.get("finisher_pid")) and rec.get("status") != "finishing":
            pid = _spawn_finisher(job_id)
            _update_job(job_id, finisher_pid=pid)
            view["finisher_restarted"] = pid
    if rec.get("launched_ts") and rec.get("status") == "running":
        jl = f"{rec['remote_root'].rstrip('/')}/{_REMOTE_JOB_DIR}/job.log"
        _rc, tail = _ssh_quick(rec["ssh_host"], rec["ssh_port"], f"tail -n {int(tail_lines)} {shlex.quote(jl)}",
                               45, check_fatal=False)
        view["job_min"] = round((now - rec["launched_ts"]) / 60, 1)
        view["job_log_tail"] = tail[-2500:]
    return view


@mcp.tool()
def stop_job(job_id: str, pull: bool = True) -> dict[str, Any]:
    """End a job now: download what exists (pull=True), destroy the instance,
    confirm it is gone. For a job that must not keep running (wrong settings,
    owner's call). Counts as a failure for the two-failure rule."""
    rec = _read_job(job_id)
    if rec is None:
        return {"status": "error", "error": "unknown job_id"}
    if rec.get("status") in _TERMINAL:
        return {"status": "already_finished", "job_status": rec.get("status")}
    done = _finish(job_id, "stopped by stop_job", None, pull=pull)
    if done is None:
        return {"status": "already_finishing", "hint": "poll_job in a minute"}
    return {"status": done.get("status"), "destroy_confirmed": done.get("destroy_confirmed"),
            "pulled": done.get("pulled"), "est_cost_usd": done.get("est_cost_usd")}


@mcp.tool()
def diagnose_failure(job_id: str) -> dict[str, Any]:
    """Classify a failed job from its downloaded logs (no ssh).

    Categories: cuda_oom, disk_full, pip_install, hf_download,
    cudnn_mismatch, illegal_memory_access, device_assert, segfault,
    driver_xid, cuda_driver, vllm_engine, gate_failed, python_error,
    timeout. Returns the category, matched lines and the next action, and
    pardons exactly one relaunch of this job script under the two-failure rule.
    """
    rec = _read_job(job_id)
    if rec is None:
        known = sorted(p.stem for p in _JOBS_DIR.glob("*.json"))[-20:]
        return {"status": "error", "error": "unknown job_id", "known_jobs": known}
    verdict = _classify(rec.get("local_dir"), rec.get("rc"))
    pardoned = False
    if rec.get("status") == "failed":
        _mark_diagnosed("job:" + rec["job_script"])
        pardoned = True
    return {
        "job_id": job_id,
        "job_status": rec.get("status"),
        "rc": rec.get("rc"),
        "finish_reason": rec.get("finish_reason"),
        "error": rec.get("error"),
        "two_failure_latch": (
            "pardoned: one run_job relaunch of this job script is now allowed"
            if pardoned
            else "no latch to pardon (job not failed)"
        ),
        **verdict,
    }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--finish":
        raise SystemExit(_finisher_main(sys.argv[2]))
    mcp.run()
