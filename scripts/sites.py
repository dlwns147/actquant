#!/usr/bin/env python3
"""Which site (machine or container) this session runs on, and its block in process/sites.md. No decisions.

  python3 scripts/sites.py            this site's block, or a NEW SITE note with the values found on this machine
  python3 scripts/sites.py get KEY    one field of this site's block (e.g. "Claude binary"); empty when unknown
  python3 scripts/sites.py name       this site's name
  python3 scripts/sites.py notes      this site's section of process/site_notes.md (`## <name>`), else the whole file
  python3 scripts/sites.py probe      this site's status probe: the block's "Probe:", else process/site_status.<first
                                     name>.sh, else process/site_status.sh; empty when none

A project moves between machines, containers and sessions; everything about the research (history, ideas, context,
memory) is in its git-tracked files, and everything about the machine is in one block per site in process/sites.md:

  ## <name> [<other host names>]        e.g. "## login  login01 login02" or "## gs14-qtopics  3f2a9c1e7b44"
  - Project root: /abs/path
  - Claude binary: /abs/path (or "auto")
  - Compute: ...
  - Assets: ...
  - Download: how models / datasets are fetched here (e.g. a CPU Slurm job), when not on this machine
  - Template clone: /abs/path
  - Site notes: process/site_notes.md (or a section of it)

The site name is $KIT_SITE when set, else the short host name (a container's host name is its id: give the block that
id as an extra name, or set KIT_SITE in the container). Old projects with the fields in CLAUDE.md's "Site" section and
no process/sites.md keep working: that section is this site's block.
"""
import glob
import os
import re
import shutil
import socket
import subprocess
import sys


def name():
    return os.environ.get("KIT_SITE") or socket.gethostname().split(".")[0]


def blocks(text):
    out, cur = {}, None
    for ln in text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", ln)
        if m:
            cur = tuple(m.group(1).replace("(", " ").replace(")", " ").replace(",", " ").split())
            out[cur] = []
        elif cur is not None:
            out[cur].append(ln)
    return out


def mine():
    """(header, lines) of this site's block; (None, lines of CLAUDE.md's Site section) for a project without sites.md."""
    n = name()
    try:
        text = open("process/sites.md", encoding="utf-8").read()
    except OSError:
        try:
            c = open("CLAUDE.md", encoding="utf-8").read()
        except OSError:
            return None, None
        b = [v for k, v in blocks(c).items() if k and k[0].lower().startswith("site")
             and any(re.match(r"^\s*-\s*(Project root|Claude binary)\s*:", ln) for ln in v)]
        if not b:
            return None, None
        r = field(b[0], "Project root")
        if r and os.path.realpath(r) != os.path.realpath(os.getcwd()):
            return None, None                       # the old fields describe another checkout: a move
        return ("CLAUDE.md", "Site"), b[0]
    for k, v in blocks(text).items():
        if n in k:
            return k, v
    return None, None


def field(lines, key):
    for ln in lines or []:
        m = re.match(r"^\s*-\s*" + re.escape(key) + r"\s*:\s*(.*)$", ln, re.I)
        if m:
            return m.group(1).strip().strip("`").split(" (")[0].strip()
    return ""


def claude_found():
    p = shutil.which("claude")
    if p and os.path.isfile(p):
        return p
    c = sorted(glob.glob(os.path.expanduser("~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
               + glob.glob(os.path.expanduser("~/.cursor-server/extensions/anthropic.claude-code-*/resources/native-binary/claude")),
               key=os.path.getmtime)
    c = [x for x in c if os.path.isfile(x) and os.access(x, os.X_OK)]
    return c[-1] if c else ""


def template_found():
    """The template clone whose hook started this session (the user-level hook), else a sibling clone."""
    for p in (os.environ.get("KIT_TEMPLATE", ""), os.path.expanduser("~/.claude/settings.json")):
        if p.endswith(".json"):
            try:
                m = re.search(r'"bash ([^"]+)/hooks/kit-hook\.sh', open(p).read())
                p = m.group(1) if m else ""
            except OSError:
                p = ""
        if p and os.path.isdir(os.path.join(p, "hooks")):
            return p
    return ""


def get(key):
    k, lines = mine()
    v = field(lines, key)
    if v and "/" not in v:
        v = shutil.which(v) or v                    # a bare command name: resolve it on PATH
    if key.lower() == "claude binary" and not (v and os.path.isfile(v) and os.access(v, os.X_OK)):
        v = claude_found()                          # "auto", empty or not executable here: the one found, else ""
    return v


def notes():
    k, _ = mine()
    try:
        text = open("process/site_notes.md", encoding="utf-8").read()
    except OSError:
        return ""
    names = set(k or ()) | {name()}
    pre = text.split("\n## ")[0].strip()          # project-wide notes before the first site section always apply
    b = blocks(text)
    for h, v in b.items():
        if names & set(h):
            return (pre + "\n\n" + "\n".join(v).strip()).strip()
    if not b:
        return text.strip()
    return (pre + f"\n\n(no `## {name()}` section in process/site_notes.md: write it before briefing an executor)").strip()


def probe():
    k, lines = mine()
    v = field(lines, "Probe")
    if v and os.path.exists(v):
        return v
    for f in ([f"process/site_status.{k[0]}.sh"] if k and k[0] != "CLAUDE.md" else []) + [f"process/site_status.{name()}.sh",
                                                                                         "process/site_status.sh"]:
        if os.path.exists(f):
            return f
    return ""


def main():
    a = sys.argv[1:]
    if a[:1] == ["name"]:
        print(name())
        return 0
    if a[:1] == ["notes"]:
        print(notes())
        return 0
    if a[:1] == ["probe"]:
        print(probe())
        return 0
    if a[:1] == ["get"] and len(a) > 1:
        print(get(" ".join(a[1:])))
        return 0
    k, lines = mine()
    if lines is None:
        try:
            gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=10).stdout.strip().replace("\n", "; ")
        except (OSError, subprocess.TimeoutExpired):
            gpus = ""
        print(f"NEW SITE {name()}: process/sites.md has no block for this machine. Before starting anything, follow "
              f"PROCESS.md 'Moving to another site' (arriving): write the block. Found here: Project root {os.getcwd()}; "
              f"Claude binary {claude_found() or 'not found'}; Template clone {template_found() or 'not found'}; "
              f"sbatch {'yes' if shutil.which('sbatch') else 'no'}; GPUs {gpus or 'none visible'}.")
        return 0
    print(f"Site {name()} ({' '.join(k)}):")
    print("\n".join(ln for ln in lines if ln.strip() and not ln.lstrip().startswith("<!--")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
