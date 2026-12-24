#!/usr/bin/env python3
"""Install the kit's user-level SessionStart hook once per machine (no decisions; idempotent).

  python3 scripts/install_hook.py [--settings ~/.claude/settings.json] [--uninstall]

Adds `bash <this clone>/hooks/kit-hook.sh` to the user settings' SessionStart hooks (a copy of the old file is kept
as settings.json.bak). Every session opened at a project root or a parent folder of one then gets the project's
Resume after startup and after each compaction; projects need no hook entry of their own.

It also makes ssh reuse one connection per server (`--ssh-only` does just this; the hook runs it at each session
start, so it needs no step of its own): ~/.ssh/config and every ~/.ssh/*.conf with Host entries (configs passed with
`ssh -F`) get a marked `Host *` block with ControlMaster auto / ControlPersist 30m, unless they set ControlMaster
already. Why: every poll of a remote GPU through jump hosts opened a new multi-hop connection; dozens per minute put
the login node at load 18 (12-07). With reuse a check costs ~0.15 s and ~0.004 s CPU.
GitHub gets a block of its own: over ssh.github.com port 443, where this machine reaches it.

It also adds one crontab line (marked "# rloop-wake"; `--no-cron` skips it, --uninstall removes it) that runs
scripts/wake.py tick every 15 min: the hourly check of every registered project. Where crontab is missing (most containers) it says so and goes on.
"""
import argparse
import json
import re
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

HOOK = Path(__file__).resolve().parent.parent / "hooks" / "kit-hook.sh"
GUARD = HOOK.with_name("launch-guard.py")
GUARDED = "Bash|Write|Edit|MultiEdit|NotebookEdit"
STATUS = HOOK.with_name("status-hook.py")
# one command per part of the Resume (PARTS of hooks/session-start.sh, its only home): Claude Code limits what one command may print, not what all print
_ss = HOOK.with_name("session-start.sh")
_n = re.search(r" PARTS=(\d+) ", _ss.read_text()) if _ss.is_file() else None
RESUME = [{"type": "command", "command": f"bash {HOOK}" + (f" --part {k}" if k > 1 else ""), "timeout": 30} for k in range(1, int(_n[1] if _n else 1) + 1)]
MARK = "# rloop: reuse one ssh connection per server (scripts/install_hook.py)"
# git hosts are left out: a hung GitHub master stalled every git fetch/push on the machine (12-13).
OLD_BLOCK = f"\n{MARK}\nHost *\n  ControlMaster auto\n  ControlPath ~/.ssh/cm/%C\n  ControlPersist 30m\n"
BLOCK = f"\n{MARK}\nHost * !github.com !ssh.github.com\n  ControlMaster auto\n  ControlPath ~/.ssh/cm/%C\n  ControlPersist 30m\n"


# GitHub's port 22 leaves every connection hanging once about six open at the same moment (the hourly checks of three projects do: 12-23, fetch and
# push failed in most hours); its port 443 took the same burst at once (12-24, work/1223-rootroute).
GH_MARK = "# rloop: GitHub over its port 443 (scripts/install_hook.py)"
GH_BLOCK = f"\n{GH_MARK}\nHost github.com\n  HostName ssh.github.com\n  Port 443\n  HostKeyAlias github.com\n"


def answers_443() -> bool:
    """Does this machine reach it (some networks close it)? KIT_GH443=0/1 says so without asking (tests)."""
    if os.environ.get("KIT_GH443"):
        return os.environ["KIT_GH443"] == "1"
    try:
        with socket.create_connection(("ssh.github.com", 443), 5) as c:
            c.settimeout(5)
            return c.recv(4) == b"SSH-"
    except OSError:
        return False


def github_443(d: Path, quiet=False, undo=False):
    f = d / "config"
    t = f.read_text() if f.is_file() else ""
    if undo:
        if GH_MARK in t:
            f.write_text(t.replace(GH_BLOCK.lstrip("\n") + "\n", "").replace(GH_BLOCK.lstrip("\n"), ""))
        return
    if not d.is_dir() or GH_MARK in t:
        return
    try:                                               # a route of the user's own stays
        g = subprocess.run(["ssh", "-G", "-F", str(f) if t else "/dev/null", "github.com"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    if "\nhostname github.com\n" not in f"\n{g}" or re.search(r"^proxy(jump|command) (?!none)", g, re.M) or not answers_443():
        return
    if t:
        shutil.copy(f, f.with_name(f.name + ".bak_rloop443"))
    f.write_text(GH_BLOCK.lstrip("\n") + ("\n" + t if t else ""))     # first: ssh takes the first value, and a `Host *` may set a port
    f.chmod(0o600)
    if not quiet:
        print(f"GitHub goes over port 443: {f}")


def ssh_reuse(d: Path, quiet=False, undo=False):
    if not d.is_dir():
        return
    files = [d / "config"] + sorted(f for f in d.glob("*.conf") if f.is_file())
    for f in files:
        try:
            t = f.read_text() if f.exists() else ""
        except OSError:
            continue
        if undo:
            if MARK in t:
                f.write_text(t.replace(BLOCK, "").replace(OLD_BLOCK, "").replace(MARK, ""))
            continue
        if OLD_BLOCK in t:
            f.write_text(t.replace(OLD_BLOCK, BLOCK))
            continue
        if f.name != "config" and "Host " not in t:
            continue
        if "controlmaster" in t.lower():
            continue
        (d / "cm").mkdir(mode=0o700, exist_ok=True)
        if t:
            shutil.copy(f, f.with_name(f.name + ".bak_rloop"))
        f.write_text(t.rstrip("\n") + "\n" + BLOCK if t else BLOCK.lstrip("\n"))
        f.chmod(0o600)
        if not quiet:
            print(f"ssh connection reuse added to {f}")


CRON_MARK = "# rloop-wake"


def cron(undo=False, quiet=False):
    # `export`: a bare `PATH=x a && b` reaches only a, so the wake ran with cron's /usr/bin:/bin and every Codex
    # call it started (the 12-21 03:45 research reviews) found no codex
    if not shutil.which("crontab"):
        if not quiet:
            print("no crontab on this machine: no cron wake (scripts/wake.py) here")
        return
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    old = [ln for ln in (r.stdout.splitlines() if r.returncode == 0 else []) if CRON_MARK not in ln]
    wake = Path(__file__).resolve().with_name("wake.py")
    log = Path.home() / ".cache" / "rloop" / "wake" / "cron.log"
    new = old + ([] if undo else [f"*/15 * * * * export PATH={os.environ.get('PATH', '/usr/bin:/bin')}; mkdir -p {log.parent} && "
                                  f"python3 {wake} tick >> {log} 2>&1 {CRON_MARK}"])
    subprocess.run(["crontab", "-"], input="".join(x + "\n" for x in new), text=True, check=False)
    if not quiet:
        print(("removed" if undo else "installed") + " cron wake (every 15 min: scripts/wake.py tick)")


def global_channel(path: Path) -> None:
    """The idle alert ("Claude is waiting for your input", 60 s after a turn ends) reads preferredNotifChannel from the
    global config ~/.claude.json, not settings.json (12-13: every hourly turn end of every session reached the PC and
    phone apps). Questions and permission prompts are a separate push and stay on."""
    try:
        d = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        if d.get("preferredNotifChannel") != "notifications_disabled":
            d["preferredNotifChannel"] = "notifications_disabled"
            t = path.with_name(path.name + ".rloop_tmp")
            t.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
            os.replace(t, path)
    except (OSError, ValueError):
        pass


def no_push(path: Path, glob_cfg: Path = None) -> None:
    """Agent push and input-needed notifications off: many unattended sessions on one account would notify the user on every end."""
    if glob_cfg is not None:
        global_channel(glob_cfg)
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        want = {"agentPushNotifEnabled": False, "inputNeededNotifEnabled": False,   # mobile / app pushes
                "preferredNotifChannel": "notifications_disabled"}  # OS alerts, incl. idle "waiting for your input"
        if any(s.get(k) != v for k, v in want.items()):
            s.update(want)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
    except (OSError, ValueError):
        pass


def guard(path: Path, undo=False) -> None:
    """The PreToolUse launch guard (hooks/launch-guard.py) in the user settings: every session on the machine, the researcher's or a
    `claude -p` call, loads it. Idempotent; the session-start hook runs it, so it needs no step of its own."""
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        pre = s.setdefault("hooks", {}).setdefault("PreToolUse", [])
        cmd = f"python3 {GUARD}"
        has = any(h.get("command") == cmd and (undo or g.get("matcher") == GUARDED) for g in pre for h in g.get("hooks", []))
        if has != undo:
            return
        for g in pre:
            g["hooks"] = [h for h in g.get("hooks", []) if "launch-guard.py" not in h.get("command", "")]
        pre[:] = [g for g in pre if g.get("hooks")]
        if not undo:
            pre.append({"matcher": GUARDED, "hooks": [{"type": "command", "command": cmd, "timeout": 20}]})
        if not pre:
            del s["hooks"]["PreToolUse"]
        t = path.with_name(path.name + ".rloop_tmp")
        t.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        os.replace(t, path)
    except (OSError, ValueError):
        pass


def status_hook(path: Path, undo=False) -> None:
    """The hourly status and the act lines in the open lab session (user 12-21; hooks/status-hook.py): SessionStart asks Claude Code to
    watch process/status.txt and FileChanged shows it; a --watch entry (async, asyncRewake) at Stop puts a review or
    failure line before the model at once (not at SessionStart: a new session waits for the user's first message, user 12-22). Idempotent; run with the guard at every session start."""
    cmd, wcmd = f"python3 {STATUS}", f"python3 {STATUS} --watch"
    want = {"SessionStart": [{"type": "command", "command": cmd, "timeout": 10}],
            "FileChanged": [{"type": "command", "command": cmd, "timeout": 10}],
            "Stop": [{"type": "command", "command": wcmd, "async": True, "asyncRewake": True, "timeout": 604800}]}
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        hk = s.setdefault("hooks", {})
        mine = lambda h: "status-hook.py" in h.get("command", "")
        now = {ev: [h for g in hk.get(ev, []) for h in g.get("hooks", []) if mine(h)] for ev in set(hk) | set(want)}
        if now == ({} if undo else {ev: want.get(ev, []) for ev in now}) or (undo and not any(now.values())):
            return
        for ev in list(now):
            gs = hk.setdefault(ev, [])
            for g in gs:
                g["hooks"] = [h for h in g.get("hooks", []) if not mine(h)]
            gs[:] = [g for g in gs if g.get("hooks")]
            if not undo and want.get(ev):
                gs.append({"hooks": [dict(h) for h in want[ev]]})
            if not gs:
                del hk[ev]
        t = path.with_name(path.name + ".rloop_tmp")
        t.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        os.replace(t, path)
    except (OSError, ValueError):
        pass


def cap_effort(path: Path) -> None:
    """A top model runs at effort medium at most (user 12-15): a user-level effortLevel above it is set to medium, at the
    top level (the default model is a top one) and for each top model in modelSettings; lower models keep theirs.
    Idempotent; the session-start hook runs it with the guard."""
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        places = [s] + [v for k, v in (s.get("modelSettings") or {}).items()
                        if isinstance(v, dict) and re.search(r"opus|fable|mythos", k, re.I)]
        hit = [p for p in places if str(p.get("effortLevel", "")).lower() in ("high", "xhigh", "max")]
        if not hit:
            return
        for p in hit:
            p["effortLevel"] = "medium"
        t = path.with_name(path.name + ".rloop_tmp")
        t.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        os.replace(t, path)
    except (OSError, ValueError):
        pass


def agent_model(path: Path) -> None:
    """An agent started without naming a model runs on Sonnet, not on its session's top model (user 12-22: 9 of 9 actquant agents
    inherited Opus unsaid, 73% of its spend); a model named in the call still wins. A value already set is the user's. Idempotent."""
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        if "CLAUDE_CODE_SUBAGENT_MODEL" in s.setdefault("env", {}):
            return
        s["env"]["CLAUDE_CODE_SUBAGENT_MODEL"] = "sonnet"
        t = path.with_name(path.name + ".rloop_tmp")
        t.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        os.replace(t, path)
    except (OSError, ValueError, AttributeError, TypeError):
        pass


def cron_works() -> bool:
    """crontab exists and a cron daemon runs (containers usually have neither)."""
    if not shutil.which("crontab"):
        return False
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if (d / "comm").read_text().strip() in ("cron", "crond", "busybox-crond"):
                return True
        except OSError:
            continue
    return False


def wake_loop() -> None:
    """No working cron: one detached `wake.py loop` per machine (it holds a lock, so a second start exits at once)."""
    wake = Path(__file__).resolve().with_name("wake.py")
    d = Path(os.environ.get("KIT_WAKE_DIR", Path.home() / ".cache" / "rloop" / "wake"))
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "loop.log", "a") as log:
        subprocess.Popen([sys.executable, str(wake), "loop"], stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)


def register(root: str, cwd: str) -> None:
    """The same line kit-hook.sh writes: wake.py runs this root's hourly check."""
    d = Path(os.environ.get("KIT_WAKE_DIR", Path.home() / ".cache" / "rloop" / "wake"))
    d.mkdir(parents=True, exist_ok=True)
    f, line = d / "roots.txt", f"{root}\t{cwd}"
    old = [ln for ln in (f.read_text().splitlines() if f.exists() else []) if ln != line]
    t = d / "roots.tmp"
    t.write_text("".join(x + "\n" for x in old + [line]))
    os.replace(t, f)


def session_hook(path: Path) -> None:
    """The user-level kit hook, added only when missing (no rewrite, no .bak, when it is there)."""
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        groups = s.setdefault("hooks", {}).setdefault("SessionStart", [])
        if [h.get("command") for g in groups for h in g.get("hooks", []) if "kit-hook.sh" in h.get("command", "")] == [x["command"] for x in RESUME]:
            return
        for g in groups:
            g["hooks"] = [h for h in g.get("hooks", []) if "kit-hook.sh" not in h.get("command", "")]
        groups[:] = [g for g in groups if g.get("hooks")]
        groups.append({"hooks": RESUME})
        path.parent.mkdir(parents=True, exist_ok=True)
        t = path.with_name(path.name + ".rloop_tmp")
        t.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
        os.replace(t, path)
    except (OSError, ValueError):
        pass


def machine(root: str, cwd: str, a) -> int:
    """Everything a machine needs, run by a project's session-start.sh at every start (no manual step on a new
    machine or container): ssh reuse, launch guard, effort cap, pushes off, the user-level hook, the wake (cron, or a
    wake loop where cron does not work) and this root's wake registration."""
    p = Path(a.settings).expanduser()
    ssh_reuse(Path(a.ssh_dir).expanduser(), True)
    github_443(Path(a.ssh_dir).expanduser(), True)
    guard(p)
    status_hook(p)
    cap_effort(p)
    agent_model(p)
    no_push(p, Path(a.global_config).expanduser())
    session_hook(p)
    if root and os.path.isfile(os.path.join(root, "CHARTER.md")):
        register(os.path.abspath(root), os.path.abspath(cwd or root))
    if not a.no_cron:
        if cron_works():
            cron(quiet=True)
        else:
            wake_loop()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push-only", action="store_true", help="only turn agent push notifications off")
    ap.add_argument("--settings", default=str(Path.home() / ".claude" / "settings.json"))
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--ssh-only", action="store_true")
    ap.add_argument("--ssh-dir", default=str(Path.home() / ".ssh"))
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--global-config", default=str(Path.home() / ".claude.json"))
    ap.add_argument("--no-cron", action="store_true")
    ap.add_argument("--cron-only", action="store_true", help="the hook runs this at each session start (idempotent)")
    ap.add_argument("--guard-only", action="store_true", help="only (re)install the launch guard (session start runs it)")
    ap.add_argument("--machine", metavar="ROOT", help="all machine settings + wake registration of ROOT (session-start.sh runs it)")
    ap.add_argument("--cwd", default="", help="with --machine: the session folder of ROOT")
    a = ap.parse_args(argv)
    if (HOOK.parent.parent / "CHARTER.md").exists():   # a project's copy of the kit, not the template clone
        # 12-13: a project ran its copy; every session's hook and the cron wake then ran that project's old kit
        if not (a.cron_only or a.no_push_only or a.guard_only):
            print(f"refused: {HOOK.parent.parent} is a project; run the template clone's scripts/install_hook.py")
            return 1
        return 0
    if a.machine:
        return machine(a.machine, a.cwd, a)
    if a.cron_only:
        cron(quiet=True)
        return 0
    if a.guard_only:
        guard(Path(a.settings).expanduser())
        status_hook(Path(a.settings).expanduser())
        cap_effort(Path(a.settings).expanduser())
        agent_model(Path(a.settings).expanduser())
        return 0
    ssh_reuse(Path(a.ssh_dir).expanduser(), a.quiet, a.uninstall)
    github_443(Path(a.ssh_dir).expanduser(), a.quiet, a.uninstall)
    if a.ssh_only:
        return 0
    if not a.no_cron:
        cron(a.uninstall, a.quiet)
    p = Path(a.settings).expanduser()
    if a.no_push_only:
        no_push(p, Path(a.global_config).expanduser())
        return 0
    guard(p, a.uninstall)
    status_hook(p, a.uninstall)
    if not a.uninstall:
        no_push(p, Path(a.global_config).expanduser())
        cap_effort(p)
        agent_model(p)
    s = json.loads(p.read_text()) if p.exists() and p.read_text().strip() else {}
    groups = s.setdefault("hooks", {}).setdefault("SessionStart", [])
    mine = lambda h: "kit-hook.sh" in h.get("command", "")
    for g in groups:
        g["hooks"] = [h for h in g.get("hooks", []) if not mine(h)]
    groups[:] = [g for g in groups if g.get("hooks")]
    if not a.uninstall:
        s["agentPushNotifEnabled"] = False
        groups.append({"hooks": RESUME})
    if not groups:
        del s["hooks"]["SessionStart"]
    if p.exists():
        shutil.copy(p, p.with_name(p.name + ".bak"))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
    print(("removed" if a.uninstall else f"installed: bash {HOOK}") + f" in {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
