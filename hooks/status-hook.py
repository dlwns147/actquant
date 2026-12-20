#!/usr/bin/env python3
"""The hourly status in the open session (user 12-21: "at every hourly check, report only the state, briefly"), with no model turn.
User-level hook, installed by scripts/install_hook.py (no per-project step), for two events:
  SessionStart: in a lab project (kit.json "mode": "lab") it asks Claude Code to watch <root>/process/status.txt (watchPaths);
  FileChanged:  when the hourly check (cron: wake.py -> hourly.py --maint -> lab.py brief) rewrites it, its lines are shown to the
                user as a terminal notification (systemMessage). The model does not see it; act lines reach the researcher through
                process/check_news.txt (the Resume, the wait).
The project root is found as kit-hook.sh finds it: the session folder, its .kit-root file, or the one project up to 3 folders below."""
import glob
import json
import os
import sys


def root(cwd: str) -> str:
    if os.path.isfile(os.path.join(cwd, "CHARTER.md")):
        return cwd
    k = os.path.join(cwd, ".kit-root")
    if os.path.isfile(k):
        r = open(k).read().strip()
        return r if os.path.isabs(r) else os.path.normpath(os.path.join(cwd, r))
    found = {os.path.dirname(p) for d in ("*", "*/*", "*/*/*") for p in glob.glob(os.path.join(cwd, d, "CHARTER.md"))}
    return found.pop() if len(found) == 1 else ""


def main() -> int:
    if os.environ.get("KIT_NO_HOOK"):
        return 0
    try:
        e = json.load(sys.stdin)
    except ValueError:
        return 0
    ev = e.get("hook_event_name", "")
    if ev == "SessionStart":
        r = root(e.get("cwd") or os.getcwd())
        try:
            lab = r and json.load(open(os.path.join(r, "kit.json"))).get("mode") == "lab"
        except (OSError, ValueError):
            lab = False
        if lab:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                                     "watchPaths": [os.path.join(os.path.abspath(r), "process", "status.txt")]}}))
    elif ev == "FileChanged":
        f = e.get("file_path", "")
        if os.path.basename(f) == "status.txt" and e.get("event") != "unlink" and os.path.isfile(f):
            t = open(f, errors="replace").read().strip()
            if t:
                print(json.dumps({"systemMessage": t[:600]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
