#!/usr/bin/env python3
"""User-level PreToolUse hook on Bash (installed by scripts/install_hook.py; the session-start hook re-installs it, so it needs no step of
its own). Every Claude session on the machine loads it. It makes no decision about research; it refuses only what harms the machine
or breaks a standing rule:
  - anywhere: a top-model call (Opus, Fable, Mythos, gpt-6.3-astra, or no model named) above effort medium (`--effort high|xhigh|max`,
    `model_reasoning_effort=...`, an effort env variable) (user 12-15);
  - in a project folder: killing by pattern (`pkill -f`, `killall`): the exact pid only;
  - in a project folder: `nohup` and a background `&` (unless the command `wait`s or uses setsid): such a job stays in the Bash call's
    process group, which Claude Code kills when the call is stopped or outlives the session (issue 261218-0745-qtopics-b90a);
    `spawn` / `bg` (scripts/kit.sh) start their own session;
  - a model / dataset download (`hf download`, snapshot_download) on a machine with no GPU and a capped user memory, unless it runs
    through srun / sbatch / ssh (12-14); on the same kind of machine parallel tests and builds (`pytest -n 4`, several pytest in the
    background, `make -j`, `xargs -P`) outside a Slurm job (12-19: every user's processes share 5 cores there)."""
import json
import os
import re
import sys
from pathlib import Path


HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2(?=\n|$)", re.S)
DL = re.compile(r"\b(?:hf|huggingface-cli)\s+download\b|snapshot_download|HF_XET_HIGH_PERFORMANCE")
ELSEWHERE = re.compile(r"\b(?:srun|sbatch|kjob|salloc|ssh)\b")
HIGH = re.compile(r"(?:--effort[=\s]+|model_reasoning_effort\s*=\s*\\?[\"']?|EFFORT(?:_LEVEL)?=[\"']?)(?:high|xhigh|max)\b", re.I)
TOP = re.compile(r"opus|fable|mythos|astra", re.I)
LOWER = re.compile(r"sonnet|haiku|gpt-6\.2-sol|\bsol\b", re.I)
ARG = re.compile(r"(?<=\s)(?:'[^']*'|\"(?:[^\"\\]|\\.)*\")")
BGJOB = re.compile(r"(?<![&>|<])&(?![&>])")
NOHUP = re.compile(r"(?:^|[;&|(`\s])nohup\s")
KILL = re.compile(r"(?:^|[;&|(`\s])(?:pkill\s+(?:[^;&|]*\s)?-\w*f|killall\s)")


PARALLEL = re.compile(r"\bpytest\b[^;&|\n]*\s(?:-n|--numprocesses)[=\s]*(?:auto|logical|[2-9]|1\d)"
                      r"|(?:^|[;&|(\s])(?:make|cmake\s+--build|ctest)\b[^;&|\n]*\s(?:-j|--jobs|--parallel)(?!\s*=?\s*1(?:\s|$))"
                      r"|(?:^|[;&|(\s])xargs\b[^;&|\n]*\s(?:-P|--max-procs)[=\s]*(?:0|[2-9]|1\d)")
PYTEST = re.compile(r"(?:^|[;&|(\s])(?:python3?\s+-m\s+)?pytest\s")


def deny(why: str) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": why}}))
    sys.exit(0)


def project_root(p: Path):
    """The project of a working folder: the nearest folder upward that is a root, points to one (.kit-root) or is a session folder registered
    by kit-hook.sh (roots.txt). 12-22: sessions opened beside or above their root had no project here, so none of these checks."""
    reg = {}
    try:
        w = Path(os.environ.get("KIT_WAKE_DIR") or Path.home() / ".cache" / "rloop" / "wake")
        reg = {c: r for r, _, c in (ln.partition("\t") for ln in (w / "roots.txt").read_text().splitlines())}
    except OSError:
        pass
    for d in [p, *p.parents][:6]:
        to = [d]
        try:
            to.append(d / (d / ".kit-root").read_text().split("\n")[0].strip())
        except OSError:
            pass
        if str(d) in reg:
            to.append(Path(reg[str(d)]))
        for r in to:
            if (r / "CHARTER.md").exists():
                return r.resolve()
    return None


def capped_mb() -> int:
    """This user's memory cap in MB on a machine with no GPU (a login node), 0 anywhere else or inside a Slurm job."""
    if os.path.exists("/dev/nvidia0") or os.environ.get("SLURM_JOB_ID"):
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from slots import user_mem
        um = user_mem()
    except Exception:
        return 0
    return um[1] if um and um[1] < 64 * 1024 else 0


def download_here(root: Path) -> str:
    """A model / dataset download on a login node is refused."""
    um = (0, capped_mb())
    if not um[1]:
        return ""
    how = site_line(root, r"Download|Model / dataset fetch")
    return (f"Download refused here (kit guard): this machine has no GPU and caps your user at {um[1] // 1024} GB for "
            "every process, editor windows included (12-14: three parallel model downloads on the login node filled it; "
            "the node stalled and every editor connection dropped). "
            + (f"This site's download: {how}" if how else
               "Run it on a compute node or the GPU server. process/sites.md has no `- Download:` line for this machine: "
               "add one (on Slurm, a CPU job: sbatch on a CPU partition / no-GPU QOS that runs the download into the "
               "assets folder; a GPU job that needs the files waits on it with --dependency=afterok) and use it."))


def site_line(root: Path, key: str) -> str:
    """This machine's `- <key>:` line (with its continuation lines) in the project's process/sites.md, or ""."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        import sites
        text = (root / "process" / "sites.md").read_text(encoding="utf-8")
        lines = next((v for k, v in sites.blocks(text).items() if sites.name() in k), [])
    except Exception:
        return ""
    out = []
    for ln in lines:
        if out and re.match(r"^\s{2,}\S", ln):
            out.append(ln.strip())
        elif out:
            break
        elif re.match(rf"^\s*-\s*(?:{key})\s*:", ln, re.I):
            out.append(ln.split(":", 1)[1].strip())
    return " ".join(out)


def main() -> None:
    try:
        d = json.load(sys.stdin)
    except ValueError:
        return
    i, cwd = d.get("tool_input") or {}, Path(d.get("cwd") or os.getcwd())
    if d.get("tool_name") != "Bash":
        return
    cmd = i.get("command") or ""
    bare = ARG.sub("''", HEREDOC.sub("", cmd))       # a whole quoted argument is text (a message body)
    if HIGH.search(bare) and (TOP.search(bare) or not LOWER.search(bare)):
        deny("A top model above effort medium is refused (kit guard, user 12-15): Opus / Fable / Mythos / "
             "gpt-6.3-astra (and a call naming no model, which defaults to the top one) run at medium or low "
             "Rerun it at medium, or name a lower model (sonnet, gpt-6.2-sol).")
    if KILL.search(cmd) and project_root(cwd):
        deny("Never kill by pattern (pkill -f / killall): on a shared machine it hits other sessions' and users' "
             "processes (12-14: a call ran pkill -f on a download). Find the exact pid (pgrep -af, check the "
             "command line) and kill that pid.")
    if project_root(cwd) and (NOHUP.search(bare) or (BGJOB.search(bare) and not re.search(r"\b(wait|setsid)\b", bare))):
        deny("No `nohup` or background `&` (kit guard): the job stays in this Bash call's process group, which Claude "
             "Code kills when the call is stopped, times out or the session ends, so it vanishes with an empty log. "
             "Start it in its own session: `source <kit>/scripts/kit.sh; spawn <log> <log> <cmd...>` (prints its pid) "
             "or `bg <E-id> <name> <hours> <cmd...>` for a helper. On a login node only for what waits (ssh, sbatch, a model call): "
             "computing goes through `bash scripts/cpu_job.sh <name> <log> '<command>'` to a Slurm node.")
    if DL.search(cmd) and not ELSEWHERE.search(cmd) and project_root(cwd):
        why = download_here(project_root(cwd))
        if why:
            deny(why)
    many = PARALLEL.search(bare) or (PYTEST.search(bare) and BGJOB.search(bare))
    here = project_root(cwd) or next((p for p in [cwd, *cwd.parents][:4] if (p / "UPGRADING.md").exists()), None)
    if many and here and not ELSEWHERE.search(cmd) and capped_mb():
        how = site_line(here, "CPU jobs")
        deny("Parallel tests / builds are refused on this login node (kit guard): all of your processes here share a "
             "few cores and a capped memory, editor windows included. Run it as a CPU job"
             + (f": {how}" if how else " (sbatch / srun on a CPU partition; add how as a `- CPU jobs:` line to this "
                "machine's block in process/sites.md)") + ", or run the one test you need, serially.")


if __name__ == "__main__":
    main()
