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

It also adds one crontab line (marked "# rloop-wake"; `--no-cron` skips it, --uninstall removes it) that runs
scripts/wake.py tick every 15 min: a project whose watch died with its client and whose session sat idle gets a PI
turn (issue 261211-0448). Where crontab is missing (most containers) it says so and goes on.
"""
import argparse
import json
import re
import os
import shutil
import subprocess
from pathlib import Path

HOOK = Path(__file__).resolve().parent.parent / "hooks" / "kit-hook.sh"
GUARD = HOOK.with_name("launch-guard.py")
MARK = "# rloop: reuse one ssh connection per server (scripts/install_hook.py)"
# git hosts are left out: a hung GitHub master stalled every git fetch/push on the machine (12-13).
OLD_BLOCK = f"\n{MARK}\nHost *\n  ControlMaster auto\n  ControlPath ~/.ssh/cm/%C\n  ControlPersist 30m\n"
BLOCK = f"\n{MARK}\nHost * !github.com !ssh.github.com\n  ControlMaster auto\n  ControlPath ~/.ssh/cm/%C\n  ControlPersist 30m\n"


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
    if not shutil.which("crontab"):
        if not quiet:
            print("no crontab on this machine: no cron wake (scripts/wake.py) here")
        return
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    old = [ln for ln in (r.stdout.splitlines() if r.returncode == 0 else []) if CRON_MARK not in ln]
    wake = Path(__file__).resolve().with_name("wake.py")
    log = Path.home() / ".cache" / "rloop" / "wake" / "cron.log"
    new = old + ([] if undo else [f"*/15 * * * * PATH={os.environ.get('PATH', '/usr/bin:/bin')} mkdir -p {log.parent} && "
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
    """The PreToolUse launch guard (hooks/launch-guard.py) in the user settings: every session on the machine, PI or
    `claude -p` executor, loads it. Idempotent; the session-start hook runs it, so it needs no step of its own."""
    try:
        s = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}
        pre = s.setdefault("hooks", {}).setdefault("PreToolUse", [])
        cmd = f"python3 {GUARD}"
        has = any(h.get("command") == cmd for g in pre for h in g.get("hooks", []))
        if has != undo:
            return
        for g in pre:
            g["hooks"] = [h for h in g.get("hooks", []) if "launch-guard.py" not in h.get("command", "")]
        pre[:] = [g for g in pre if g.get("hooks")]
        if not undo:
            pre.append({"matcher": "Bash", "hooks": [{"type": "command", "command": cmd, "timeout": 20}]})
        if not pre:
            del s["hooks"]["PreToolUse"]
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
    a = ap.parse_args(argv)
    if (HOOK.parent.parent / "CHARTER.md").exists():   # a project's copy of the kit, not the template clone
        # 12-13: a project ran its copy; every session's hook and the cron wake then ran that project's old kit
        if not (a.cron_only or a.no_push_only or a.guard_only):
            print(f"refused: {HOOK.parent.parent} is a project; run the template clone's scripts/install_hook.py")
            return 1
        return 0
    if a.cron_only:
        cron(quiet=True)
        return 0
    if a.guard_only:
        guard(Path(a.settings).expanduser())
        cap_effort(Path(a.settings).expanduser())
        return 0
    ssh_reuse(Path(a.ssh_dir).expanduser(), a.quiet, a.uninstall)
    if a.ssh_only:
        return 0
    if not a.no_cron:
        cron(a.uninstall, a.quiet)
    p = Path(a.settings).expanduser()
    if a.no_push_only:
        no_push(p, Path(a.global_config).expanduser())
        return 0
    guard(p, a.uninstall)
    if not a.uninstall:
        no_push(p, Path(a.global_config).expanduser())
        cap_effort(p)
    s = json.loads(p.read_text()) if p.exists() and p.read_text().strip() else {}
    groups = s.setdefault("hooks", {}).setdefault("SessionStart", [])
    mine = lambda h: "kit-hook.sh" in h.get("command", "")
    for g in groups:
        g["hooks"] = [h for h in g.get("hooks", []) if not mine(h)]
    groups[:] = [g for g in groups if g.get("hooks")]
    if not a.uninstall:
        s["agentPushNotifEnabled"] = False
        groups.append({"hooks": [{"type": "command", "command": f"bash {HOOK}", "timeout": 30}]})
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
