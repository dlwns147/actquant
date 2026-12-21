#!/usr/bin/env python3
"""Bring this project's copy of the kit to the template's main. Decides nothing: it copies, merges and lists. Run from the project root.

  python3 scripts/kit_sync.py           now (the user asks for an update, or a row below says so)
  python3 scripts/kit_sync.py --auto    from hourly.py: when EVERY_H (1 h by default, user 12-20; 11 h in f24cd11 kept a fix from the
                                        projects for 10 h) passed since the last sync, or at once when a new row is marked URGENT

PROCESS.md, scripts/, prompts/, hooks/, templates/ (12-20: three PIs spent 87 calls in 12 h doing this by hand):
  a file the project never changed -> replaced; a file new in the kit -> added; a file the project changed -> three-way merge; a merge
  that conflicts -> left as it is and listed; a file the project removed -> left alone; a file the kit dropped -> removed (an edited one kept in process/kit_retired/).
CLAUDE.md: rebuilt from templates/CLAUDE.md (templates/LAB.md when kit.json says "mode": "lab") the same way, the title and the `project:` fields kept; then its `Kit:` line.
What is left for the PI (a row of UPGRADING.md that asks for more than copying, a conflict) goes to process/kit_todo.md, shown at
every hourly script check (again after 12 h) until its line is deleted. CLAUDE.md lines a sync changed go to
process/kit_rules.md, which the PI's next wait says once in its wake (the running session still holds the old text). The template is read from git objects, so a clone somebody edits is safe to read.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PARTS = ["PROCESS.md", "scripts", "prompts", "hooks", "templates"]
EVERY_H = 1                                                # the default interval (user 12-20); URGENT rows skip it
STAMP, TODO = Path("process/kit_sync.json"), Path("process/kit_todo.md")
FIELD = re.compile(r"<!-- project:(\w+) -->.*?<!-- /project:\1 -->", re.S)


def clone() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sites
    return next((c for c in (sites.get("template clone"), sites.template_found())
                 if c and os.path.isdir(os.path.join(c, ".git")) and not os.path.exists(os.path.join(c, "CHARTER.md"))), "")


def git(c: str, *a: str, check: bool = True) -> bytes:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        ssh = (json.loads(Path("kit.json").read_text()).get("issues") or {}).get("ssh_command")
    except (OSError, ValueError):
        ssh = None
    if ssh:
        env["GIT_SSH_COMMAND"] = ssh
    r = subprocess.run(["git", "-C", c, *a], capture_output=True, env=env, timeout=90)
    if check and r.returncode:
        raise RuntimeError(f"git {a[0]}: {r.stderr.decode(errors='replace').strip()[:200]}")
    return r.stdout if r.returncode == 0 else b""


def tree(c: str, rev: str) -> dict:
    out = {}
    for ln in git(c, "ls-tree", "-r", rev, "--", *PARTS).decode().splitlines():
        meta, f = ln.split("\t", 1)
        out[f] = (meta.split()[2], meta.split()[0])
    return out


def put(p: Path, data: bytes, mode: int) -> None:
    """A new file moved into place: a script that is running keeps reading its old one."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.chmod(mode)
    os.replace(tmp, p)


def merge(ours: bytes, base: bytes, theirs: bytes, name: str):
    """The three-way merge, or None when it conflicts or the result does not parse."""
    with tempfile.TemporaryDirectory() as d:
        fs = []
        for n, b in (("ours", ours), ("base", base), ("theirs", theirs)):
            fs.append(os.path.join(d, n))
            Path(fs[-1]).write_bytes(b)
        r = subprocess.run(["git", "merge-file", "-p", *fs], capture_output=True)
        if r.returncode:
            return None
        Path(fs[0]).write_bytes(r.stdout)
        if name.endswith(".sh") and subprocess.run(["bash", "-n", fs[0]], capture_output=True).returncode:
            return None
    if name.endswith(".py"):
        try:
            compile(r.stdout, name, "exec")
        except (SyntaxError, ValueError):
            return None
    return r.stdout


def lab_mode() -> bool:
    try:
        d = json.loads(Path("kit.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and d.get("mode") == "lab"


def render(tpl: str, mine: str) -> str:
    """The template's CLAUDE.md with this project's title and `project:` fields."""
    f = {m.group(1): m.group(0) for m in FIELD.finditer(mine)}
    t = FIELD.sub(lambda m: f.get(m.group(1), m.group(0)), tpl)
    h = re.match(r"# .*", mine)
    if h and "researcher instructions" in tpl[:200]:   # lab mode's title (templates/LAB.md): the project name kept, the role named
        return re.sub(r"\A# .*", lambda _: re.sub(r"PI instructions", "researcher instructions", h.group(0)), t)
    if h and "PI instructions" in tpl[:200]:
        return re.sub(r"\A# .*", lambda _: re.sub(r"researcher instructions", "PI instructions", h.group(0)), t)
    return re.sub(r"\A# .*", lambda _: h.group(0), t) if h else t


def left_to_do(row: str) -> str:
    """What a row asks beyond copying, '' when nothing: after `sync;` or, in older rows, after the first `Copy ...` sentence."""
    a = [x.strip() for x in row.strip().strip("|").split(" | ")][-1]
    a = re.sub(r"[;,]?\s*\bURGENT\b[;,.]?", "", a).strip()    # a flag for the interval (main), never an act (12-21: `sync; URGENT` became a to-do)
    if re.match(r"(sync|none)\b", a, re.I):
        return re.sub(r"^\w+[\s;.:,]*(then:?\s*)?", "", a)
    if a.startswith("Copy "):
        m = re.search(r"[;.]\s+(.*)", a, re.S)
        return m.group(1) if m else ""
    return a


def rows(text: str) -> list:
    return [ln for ln in text.splitlines() if re.match(r"\| `?[0-9a-f]{7,40}`? \|", ln)]


def main(argv=None) -> int:
    auto = "--auto" in (sys.argv[1:] if argv is None else argv)
    if not Path("CLAUDE.md").exists() or not Path("process").is_dir():
        print("kit_sync.py: run it from a project root (CLAUDE.md, process/)")
        return 1
    mine = Path("CLAUDE.md").read_text(encoding="utf-8")
    m = re.search(r"(Kit:\s*`?)([0-9a-f]{7,40})", mine)
    c = clone()
    if not m or not c:
        print("UNKNOWN: " + ("no `Kit:` commit in CLAUDE.md" if not m else "no template clone on this machine (process/sites.md `Template clone:`)"))
        return 1
    kit = m.group(2)
    try:
        git(c, "fetch", "-q", "origin", "main")
        head = git(c, "rev-parse", "FETCH_HEAD").decode().strip()
        show = lambda rev, f: git(c, "show", f"{rev}:{f}", check=False)
        had = set(rows(show(kit, "UPGRADING.md").decode(errors="replace")))
        new = [r for r in rows(show(head, "UPGRADING.md").decode(errors="replace")) if r not in had]
        old_t, new_t = tree(c, kit), tree(c, head)
        tp = "templates/LAB.md" if lab_mode() else "templates/CLAUDE.md"      # lab mode (scripts/lab.py): the researcher's instructions
        t0, t1 = (git(c, "show", f"{r}:{tp}", check=False).decode() for r in (kit, head))
        if not t0:                                         # LAB.md newer than the project's kit: lab.py switch rendered the local copy
            t0 = Path(tp).read_text(encoding="utf-8") if Path(tp).is_file() else t1
        if "<!-- project:kit -->" not in t1:
            raise RuntimeError(f"{tp} without its project:kit field")
    except (RuntimeError, subprocess.TimeoutExpired, ValueError) as e:
        print(f"UNKNOWN: template not read ({e})")
        return 1
    try:
        last = float(json.loads(STAMP.read_text())["t"])
    except (OSError, ValueError, KeyError, TypeError):
        last = 0.0
    stamp = lambda: STAMP.write_text(json.dumps({"t": time.time(), "kit": head[:7]}) + "\n")
    if head.startswith(kit):
        stamp()
        print(f"kit up to date ({kit})")
        return 0
    if auto and time.time() - last < EVERY_H * 3600 - 600 and not any("URGENT" in r for r in new):   # 10 min slack: the hourly check drifts
        print(f"kit behind, none urgent: synced by itself after {time.strftime('%H:%M', time.localtime(last + EVERY_H * 3600 - 600))}")
        return 0
    done, merged, todo, rules = [], [], [], []
    for f, (sha, mode) in sorted(new_t.items()):
        p, base = Path(f), old_t.get(f)
        if base and base[0] == sha:
            continue
        theirs = git(c, "cat-file", "blob", sha)
        if not p.exists():
            if base:
                continue                                   # the project removed it
            put(p, theirs, int(mode[-3:], 8)); done.append(f)
            continue
        ours = p.read_bytes()
        if ours == theirs:
            continue
        b = git(c, "cat-file", "blob", base[0]) if base else b""
        if base and ours == b:
            put(p, theirs, int(mode[-3:], 8)); done.append(f)
            continue
        r = merge(ours, b, theirs, f)
        if r is not None and p.read_bytes() != ours:
            r = None                                       # edited while this ran
        if r is None:
            todo.append(f"- {f}: the project's own edits conflict with the kit's change `{kit}..{head[:7]}`: merge it by hand")
        else:
            put(p, r, p.stat().st_mode & 0o777); merged.append(f)
    gone = []
    for f, (sha, _) in sorted(old_t.items()):              # a file the kit dropped (12-21: lab only, the PI process deleted)
        p = Path(f)
        if f in new_t or not p.is_file():
            continue
        if p.read_bytes() != git(c, "cat-file", "blob", sha):  # the project changed it: kept aside, never lost
            put(Path("process/kit_retired") / f, p.read_bytes(), 0o644)
        p.unlink(); gone.append(f)
        d = p.parent
        while d != Path(".") and d.is_dir() and not any(d.iterdir()):
            d.rmdir(); d = d.parent
    mine = Path("CLAUDE.md").read_text(encoding="utf-8")       # again: the session may have edited it meanwhile
    read = mine
    want = render(t1, mine)
    if t0 != t1:
        r = want.encode() if mine == render(t0, mine) else merge(mine.encode(), render(t0, mine).encode(), want.encode(), "CLAUDE.md")
        if r is None:
            todo.append(f"- CLAUDE.md: the project's own edits outside the `project:` fields conflict with templates/CLAUDE.md `{kit}..{head[:7]}`: merge by hand")
        else:
            was, mine = mine.splitlines(), r.decode()
            done.append("CLAUDE.md")
            rules = [ln for ln in mine.splitlines() if ln.strip() and ln not in was]   # the session still holds the old text
    for r in new:
        a = left_to_do(r)
        if a:
            todo.append(f"- {r.split('|')[1].strip()}: {a}")
    if TODO.exists() and re.search(r"^- [0-9a-f]{7,40}: URGENT\s*$", TODO.read_text(), re.M):   # to-dos the old reading made
        put(TODO, "".join(ln for ln in TODO.read_text().splitlines(True) if not re.match(r"^- [0-9a-f]{7,40}: URGENT\s*$", ln)).encode(), 0o644)
    if todo:                                               # before `Kit:` moves: a sync that dies here is simply done again
        had_todo = TODO.read_text() if TODO.exists() else ""
        put(TODO, (had_todo + "".join(x + "\n" for x in todo if x not in had_todo)).encode(), 0o644)
    if Path("CLAUDE.md").read_text(encoding="utf-8") != read:
        print("CLAUDE.md was edited while this ran: run kit_sync.py again")
        return 1
    mine = re.sub(r"(Kit:\s*`?)[0-9a-f]{7,40}", lambda x: x.group(1) + head[:7], mine, count=1)
    put(Path("CLAUDE.md"), mine.encode(), Path("CLAUDE.md").stat().st_mode & 0o777)
    if rules:                                              # said once by the next wait (watch.py), the session holds the old text
        kr = Path("process/kit_rules.md")
        put(kr, ((kr.read_text(errors="replace") if kr.exists() else "") + "".join(x + "\n" for x in rules)).encode(), 0o644)
    stamp()
    if git(c, "branch", "--show-current", check=False).strip() == b"main" and not git(c, "status", "--porcelain", "-uno").strip():   # a clone nobody edits follows main; its hook installer runs
        git(c, "merge", "-q", "--ff-only", "FETCH_HEAD", check=False)
        hook = Path(c) / "scripts" / "install_hook.py"
        if hook.exists():
            subprocess.run([sys.executable, str(hook), "--no-push-only"], capture_output=True, timeout=60)
    print(f"kit {kit} -> {head[:7]}: {len(done)} file(s) updated" + (f", merged with local edits: {', '.join(merged)}" if merged else "")
          + (f", {len(gone)} the kit dropped removed (an edited one kept in process/kit_retired/)" if gone else ""))
    for r in new:
        t = re.search(r"\*\*(.+?)\*\*", r)
        print("  new: " + (t.group(1) if t else r.split(" | ")[1][:160]))
    if rules:
        print("CLAUDE.md lines that changed (they hold from now on):\n" + "\n".join(rules)[:5000])
    print("\n".join(["TO DO (process/kit_todo.md; delete a line when done):"] + todo) if todo else "nothing left for the PI")
    return 0


if __name__ == "__main__":
    sys.exit(main())
