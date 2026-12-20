#!/usr/bin/env python3
"""User-level PreToolUse hook on Bash and the file-writing tools (installed by scripts/install_hook.py; the session-start hook re-installs it, so
it needs no step of its own). Every Claude session on the machine loads it, PI sessions and `claude -p` executors
alike. It makes no decision: it refuses to start an experiment's full run, `bash <root>/experiments/<E>/code/launch.sh`,
unless the experiment's lock passed (scripts/packet.py lock_ok: a matching lock naming a passing review or fix check)
and its newest pre-launch check `launch_N.md` says `ok_to_launch: true` and is newer than every file in code/
(PROCESS.md step 5). 12-14 audit: in 48 h three projects ran no launch check at all and one launched over two
failed checks; 19 jobs failed after launch.
Commands that do not start launch.sh (cat, grep, bash -n, editing) pass; folders without CHARTER.md are not projects
and pass. Not retroactive: an experiment locked before LAUNCH_GUARD_SINCE whose jobs.jsonl already has lines (it was
launched; this is a retry) passes.
In a project folder it also refuses killing by pattern (`pkill -f`, `killall`): the exact pid only; and a model /
dataset download (`hf download`, snapshot_download) on a machine with no GPU and a capped user memory, unless it
runs through srun / sbatch / ssh (12-14). On the same kind of machine it refuses parallel tests and builds
(`pytest -n 4`, several pytest in the background, `make -j`, `xargs -P`) outside a Slurm job (12-19: every user's
processes share 5 cores there).
Anywhere on the machine it refuses starting a top-model call (Opus, Fable, Mythos, gpt-6.3-astra, or no model named)
above effort medium (`--effort high|xhigh|max`, `model_reasoning_effort=...`, an effort env variable) (user 12-15).
In a project folder it refuses code written under experiments/ by a session a person talks to (Write, Edit, a redirect, tee, sed -i, cp, mv):
the PI briefs, an executor (`claude -p`, started by `ex`) writes the code (user 12-20). A project in lab mode (kit.json "mode": "lab")
gets neither this nor the launch check: its researcher codes and runs; the machine-safety refusals stay.
In a project folder it refuses `nohup` and a background `&` (unless the command `wait`s or uses setsid): such a job
stays in the Bash call's process group, which Claude Code kills when the call is stopped or outlives the session
(issue 261218-0745-qtopics-b90a: three chains vanished with empty logs); `spawn` / `bg` start their own session."""
import json
import os
import re
import sys
from pathlib import Path

LAUNCH_GUARD_SINCE = 1797208800   # 2026-12-14 09:40 KST
RUN = re.compile(r"(?:^|[;&|(`\n])\s*(?:(?:nohup|setsid|exec|time|timeout\s+\S+|env(?:\s+\w+=\S+)+|\w+=\S+|spawn\s+\S+\s+\S+|bg\s+\S+\s+\S+\s+\S+)\s+)*"
                 r"(?:(?:bash|sh)\s+((?:-\S+\s+)*))?([^\s;&|)`'\"]*launch\.sh)(?=$|[\s;&|)`'\"])")


HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2(?=\n|$)", re.S)
QUOTED = re.compile(r"(-c\s+)?(?:'[^']*'|\"(?:[^\"\\]|\\.)*\")")
DL = re.compile(r"\b(?:hf|huggingface-cli)\s+download\b|snapshot_download|HF_XET_HIGH_PERFORMANCE")
ELSEWHERE = re.compile(r"\b(?:srun|sbatch|salloc|ssh)\b")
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


CODE = re.compile(r"(?:^|/)experiments/(?:E-|\$).+\.(?:py|sh|bash|ipynb|c|cc|cpp|cu|h|hpp|rs|js|ts|r|jl|pl|sbatch|slurm)$", re.I)
WRITES = re.compile(r"(?<![<>=-])>>?\|?\s*([^\s;|&()<>]+)|\btee\s+(?:-a\s+)?([^\s;|&()<>]+)")
EDITS = re.compile(r"(?:^|[;&|(\n])\s*(sed\s+(?=[^;&|\n]*-\w*i)|cp\s|mv\s|install\s)([^;&|\n]*)")


def typed() -> bool:
    """A session a person talks to, not a `claude -p` call (executor, scout, reviewer); unknown -> False."""
    p = os.environ.get("KIT_TEST_PPID") or str(os.getppid())
    for _ in range(8):
        if not p.isdigit() or int(p) <= 1:
            return False
        try:
            a = Path(f"/proc/{p}/cmdline").read_bytes().decode(errors="replace").split("\0")
            up = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1]
        except (OSError, IndexError):
            return False
        if Path(a[0]).name == "claude" or (len(a) > 1 and Path(a[0]).name == "node" and Path(a[1]).name in ("claude", "cli.js")):
            return "-p" not in a and "--print" not in a
        p = up
    return False


def code_written(cmd: str, cwd: Path) -> str:
    """The code file under experiments/ this command writes, or ''. Text inside quotes with spaces (an ssh command, a message) is not read."""
    t = re.sub(r"'([^'\s]*)'|\"([^\"\s]*)\"", lambda m: m.group(1) or m.group(2) or "", HEREDOC.sub(lambda m: m.group(0).split("\n")[0] + "\n", cmd))
    t = re.sub(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"", "''", t)
    def hit(x):
        y = x if re.match(r"[/$~]", x) else os.path.normpath(str(cwd / x))
        return bool(CODE.search(y)) or bool(re.match(r"\$\{?\w+\}?/code/.*\.(?:py|sh|ipynb|cu|cpp)$", x))
    for part in re.split(r"&&|\|\||[;\n]", t):               # a plain `cd` moves the relative names after it
        go = re.match(r"\s*cd\s+([^\s$]+)\s*$", part)
        if go:
            cwd = Path(os.path.normpath(str(cwd / os.path.expanduser(go.group(1)))))
            continue
        x = written(part, hit)
        if x:
            return x
    return ""


def written(t: str, hit) -> str:
    for m in WRITES.finditer(t):
        x = m.group(1) or m.group(2)
        if ":" not in x and hit(x):
            return x
    for m in EDITS.finditer(t):
        a = [x for x in m.group(2).split() if not x.startswith("-") and not re.match(r"[12]?>", x)]
        if m.group(1).startswith("sed"):
            got = next((x for x in a if hit(x)), "")
        else:                                              # the last word is where it goes: a file, or a folder the sources land in
            got = next((z for z in ([a[-1]] + [a[-1].rstrip("/") + "/" + x.rsplit("/", 1)[-1] for x in a[:-1]]) if hit(z)), "") if len(a) > 1 else ""
        if got:
            return got
    return ""


def deny(why: str) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": why}}))
    sys.exit(0)


def project_root(p: Path):
    for d in [p, *p.parents][:6]:
        if (d / "CHARTER.md").exists():
            return d
    return None


def lab(root) -> bool:
    """The project runs in lab mode (kit.json "mode": "lab", scripts/lab.py): its researcher writes and runs its own code; no
    pre-run approval. Read from the project the command or file belongs to; malformed or missing -> not lab."""
    try:
        d = json.loads((Path(root) / "kit.json").read_text())
    except (OSError, ValueError, TypeError):
        return False
    return isinstance(d, dict) and d.get("mode") == "lab"


def check(exp: Path) -> str:
    """Empty when the full run may start; else why not."""
    lock = exp / "prereg.lock"
    jobs = exp / "jobs.jsonl"
    if lock.exists() and lock.stat().st_mtime < LAUNCH_GUARD_SINCE and jobs.exists() and jobs.stat().st_size:
        return ""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from packet import lock_ok
        why = lock_ok(exp)
    except Exception:                                  # noqa: BLE001
        why = ""
    if why:
        return why
    if not lock.exists():
        return f"{exp.name}: no prereg.lock (PROCESS step 4: a full run starts only after the lock)"
    checks = sorted(exp.glob("launch_*.md"), key=lambda f: int(re.sub(r"\D", "", f.stem) or 0))
    if not checks:
        return (f"{exp.name}: no pre-launch check (PROCESS.md step 5): build the packet, run `cxl` to "
                f"{exp}/launch_1.md, launch when it says ok_to_launch: true")
    last = checks[-1]
    if not re.search(r"ok_to_launch:\s*true", last.read_text(errors="ignore")):
        return (f"{exp.name}: the newest check {last.name} does not say ok_to_launch: true: a fix round, smoke again, "
                "then a recheck (PROCESS.md step 5); a failed check is never launched over")
    code = [f for f in (exp / "code").rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    newer = [f for f in code if f.stat().st_mtime > last.stat().st_mtime + 1]
    if newer:
        return (f"{exp.name}: code changed after {last.name} ({', '.join(str(f.relative_to(exp)) for f in newer[:3])}): "
                "recheck the change first (PROCESS.md step 5)")
    return ""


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
    cmd = i.get("command") or "" if d.get("tool_name") == "Bash" else ""
    out = code_written(cmd, cwd) if cmd else str(i.get("file_path") or i.get("notebook_path") or "")
    if out and (cmd or CODE.search(out)):
        root = project_root(Path(out).parent if out.startswith("/") else cwd)
        if root and (root / "process").is_dir() and typed() and not lab(root):
            deny(f"You do not write experiment code (kit guard, user 12-20): {out}. Say what it must do in a brief and start an executor: "
                 "`source scripts/kit.sh; ex <E-id> pN` (PROCESS.md \"Step 5: Write the brief\"); it writes, tests and runs it. A number you need from finished rows is a probe brief too.")
    if d.get("tool_name") != "Bash":
        return
    bare = ARG.sub("''", HEREDOC.sub("", cmd))       # a whole quoted argument is text (a message body)
    if HIGH.search(bare) and (TOP.search(bare) or not LOWER.search(bare)):
        deny("A top model above effort medium is refused (kit guard, user 12-15): Opus / Fable / Mythos / "
             "gpt-6.3-astra (and a call naming no model, which defaults to the top one) run at medium or low "
             "(PROCESS.md \"Effort cap\"). Rerun it at medium, or name a lower model (sonnet, gpt-6.2-sol).")
    if KILL.search(cmd) and project_root(cwd):
        deny("Never kill by pattern (pkill -f / killall): on a shared machine it hits other sessions' and users' "
             "processes (12-14: an executor ran pkill -f on a download). Find the exact pid (pgrep -af, check the "
             "command line) and kill that pid.")
    if project_root(cwd) and (NOHUP.search(bare) or (BGJOB.search(bare) and not re.search(r"\b(wait|setsid)\b", bare))):
        deny("No `nohup` or background `&` (kit guard): the job stays in this Bash call's process group, which Claude "
             "Code kills when the call is stopped, times out or the session ends, so it vanishes with an empty log. "
             "Start it in its own session: `source <kit>/scripts/kit.sh; spawn <log> <log> <cmd...>` (prints its pid) "
             "or `bg <E|pi> <name> <hours> <cmd...>` for a helper (PROCESS.md \"Detached jobs\").")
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
    if "launch.sh" not in cmd:
        return
    cmd = HEREDOC.sub("", cmd)                          # text written into a file or issue body is not a command
    cmd = QUOTED.sub(lambda q: q.group(0) if q.group(1) else "''", cmd)
    for m in RUN.finditer(cmd):
        flags, path = m.group(1) or "", m.group(2)
        if re.search(r"(?:^|\s)-\w*n", flags):        # bash -n: a syntax check
            continue
        if "$" in path or not path.endswith("code/launch.sh"):
            if not path.endswith("code/launch.sh") and "experiments/" not in cmd + str(cwd):
                continue
            if project_root(cwd) and not lab(project_root(cwd)):
                deny("Write the launch.sh path out literally (experiments/E-XXXX/code/launch.sh): the kit's launch "
                     "guard checks that experiment's lock and pre-launch check before a full run.")
            continue
        p = Path(os.path.expanduser(path))
        p = p if p.is_absolute() else cwd / p
        if p.parent.name != "code" or not project_root(p.parent.parent) or lab(project_root(p.parent.parent)):
            continue
        why = check(p.parent.parent.resolve())
        if why:
            deny("Launch refused (kit launch guard): " + why)


if __name__ == "__main__":
    main()
