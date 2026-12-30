#!/usr/bin/env python3
"""The project's hourly check (no decision). scripts/wake.py runs `--maint` from cron for every registered project, its only owner
(user 12-20): the kit update (kit_sync.py ran just before), the site's cleanup, run ends, the GPU probe, the research review, the inbox,
checks owed, idleness; the records committed and pushed; what needs the researcher goes to process/check_news.txt (hooks/status-hook.py
gives it to the project's owning session) and the hourly status to process/status.txt (shown by a hook, no model turn). Wakes nobody.

  python3 scripts/hourly.py --maint    the check (cron, scripts/wake.py)
  python3 scripts/hourly.py --scratch  the run-host scratch sweep (every check starts it detached; sites.md `- Run scratch:` lines)
  python3 scripts/hourly.py            every fact in one block, for when the user asks for the state

A part that fails or times out says so: a missing fact is never shown as a healthy one. The site's cleanup script (process/site_cleanup.
<site>.sh, else process/site_cleanup.sh; user 12-15) removes its temporary files, when the project has one; investigations' files are the sweep's (`scratch`).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(label: str, cmd: list, timeout: int) -> str:
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + (r.stderr if r.returncode else "")).strip()
        state = "" if r.returncode == 0 else f" rc {r.returncode}"
        if r.returncode and not out:
            out = "UNKNOWN: failed with no output"
    except subprocess.TimeoutExpired:
        out, state = f"UNKNOWN: timed out after {timeout} s", " timeout"
    except OSError as e:
        out, state = f"UNKNOWN: {e}", " error"
    print(f"=== {label} ({time.time() - t:.0f} s{state}) ===")
    print(out or "(nothing)")
    return out


def cleanup_script() -> str:
    """This site's cleanup script: site_cleanup.<block name>.sh, site_cleanup.<host>.sh, else site_cleanup.sh."""
    names = []
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("kit_sites", HERE / "sites.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        k, _ = m.mine()
        names = ([k[0]] if k and k[0] != "CLAUDE.md" else []) + [m.name()]
    except Exception:                                  # noqa: BLE001
        pass
    for f in [f"process/site_cleanup.{n}.sh" for n in names] + ["process/site_cleanup.sh"]:
        if Path(f).exists():
            return f
    return ""


SCRATCH_LIST = r'''
for g in "$@"; do for p in $g; do [ -e "$p" ] || continue
  r=$(find "$p" -mmin -1440 -print -quit 2>/dev/null); k=$(du -sk "$p" 2>/dev/null | cut -f1)
  printf '%s\t%s\t%s\n' "$p" "${r:+recent}" "${k:-0}"; done; done
'''
# `:: <names>`: only the files of LARGE and more whose name is one of these; what else the folder holds (logs, scores, code) stays.
LARGE = 51200                                          # KB
LARGE_LIST = r'''
n=$1; shift; names=("${@:1:n}"); shift "$n"; OF="-user $(id -u)"; w=(); for x in "${names[@]}"; do w+=(-o -name "$x"); done; w=("${w[@]:1}")
big() { find "$1" -xdev -type f $OF -size +KBk \( "${w[@]}" \) "${@:2}"; }
if [ "$DO" = remove ]; then                              # the folders as they were checked: never expanded again; the files as they were listed
  for p in "$@"; do
    l=$(mktemp) && big "$p" -printf '%s\t%TY-%Tm-%Td\t%P\0' > "$l" || exit 9
    { date '+# removed %F %H:%M by the hourly check (investigation closed, no open one names it): bytes, date, path'; tr '\0' '\n' < "$l"; } >> "$p/REMOVED_LARGE_FILES.txt" || exit 9
    while IFS=$'\t' read -r -d '' s d f; do [ "$(stat -c %s "$p/$f")" = "$s" ] && rm -f -- "$p/$f" || exit 9; done < "$l"
    rm -f "$l"; done; exit 0; fi
for g in "$@"; do for p in $g; do [ -d "$p" ] && [ ! -L "$p" ] || continue
  [[ ${p##*/} =~ ^E-[0-9]+ && " $OK " != *" $BASH_REMATCH "* ]] && { printf '%s\t\t0\n' "$p"; continue; }             # open or unknown: not walked
  read -r k o < <(OF=; big "$p" -printf '%U %k\n' 2>/dev/null | awk -v u="$(id -u)" '$1 == u {k += $2; next} {o += $2} END {print k+0, o+0}')
  if [ "$k" = 0 ]; then [ "$o" = 0 ] || printf '%s\tforeign\t%s\n' "$p" "$o"; continue; fi    # none this account may remove: said, not passed over
  r=$(find "$p" -mmin -1440 -print -quit 2>&1)           # an error counts as recent: not looked through, not removed
  printf '%s\t%s\t%s\n' "$p" "${r:+recent}" "$k"; done; done
'''.replace("KBk", f"{LARGE - 1}k")


# An investigation with this line in its log.md (written by `lab.py new` from 12-28) says of its storage folders: temporary as a whole. Its folders are listed and
# removed by what lies directly in them, so a link is never followed and what is kept beside is never touched.
TEMPORARY = "- Storage: "
TEMP_LIST = r'''
for g in "$@"; do for p in $g; do [ -d "$p" ] && [ ! -L "$p" ] || continue
  [[ ${p##*/} =~ ^(E-[0-9]+)(_.*)?$ && " $OK " == *" ${BASH_REMATCH[1]} "* ]] || continue
  while IFS= read -r -d '' c; do
    o=$(find "$c" -xdev ! -user "$(id -u)" -print -quit 2>&1); r=$(find "$c" -mmin -1440 -print -quit 2>&1); k=$(du -skx "$c" 2>/dev/null | cut -f1)      # an error counts as recent
    [[ $c == *$'\n'* || $c == *$'\t'* ]] || printf '%s\t%s\t%s\n' "$c" "$([ "$(id -u)" != 0 ] && [ -n "$o" ] && echo foreign || echo "${r:+recent}")" "${k:-0}"
  done < <(find "$p" -mindepth 1 -maxdepth 1 ! -name keep ! -name REMOVED_FILES.txt -print0); done; done
'''
TEMP_REMOVE = r'''
for c in "$@"; do d=${c%/*}; [ -e "$c" ] || [ -L "$c" ] || continue; [ -L "$d" ] && exit 9
  while read -r _ _ _ _ m _; do printf -v m %b "$m"; case "$m/" in "$c"/*) exit 9;; esac; done < /proc/self/mountinfo || exit 9          # something is mounted in it
  [ -z "$(find "$c" -mmin -1440 -print -quit 2>&1)" ] || { echo "changed: $c"; continue; }                        # looked at once more, just before
  { date '+# removed %F %H:%M by the hourly check (investigation closed, its storage is temporary): bytes, date, path of the files of 1 MB and more'
    find "$c" -xdev -type f -size +1023k -printf '%s\t%TY-%Tm-%Td\t%p\n'; } >> "$d/REMOVED_FILES.txt" || exit 9
  rm -rf --one-file-system -- "$c" || exit 9; done
'''


def tz() -> str:
    """This machine's offset for the shell of a route: a container's clock is UTC and needs no zone files for this form (12-28: a removal of 13:02 was written down as 04:02)."""
    m = -time.localtime().tm_gmtoff // 60
    return f"TZ='<LOC>{'-' if m < 0 else ''}{abs(m) // 60}:{abs(m) % 60:02d}'"


def temporary() -> set:
    """The investigations whose storage folders are temporary."""
    return {f.parent.name for f in Path("experiments").glob("E-*/log.md") if f"\n{TEMPORARY}" in f.read_text(errors="replace").split("## Notebook", 1)[0]}


ASSETS = re.compile(r"^\s*-\s*Assets:\s*`?(/[^\s<>`,;]*[^\s<>`,;/])(?:/<E>|/?(?=[\s`,;]|$))")


def places() -> list:
    """[(route, [folder/E-*], the line)] of this machine's storage for investigations: the `Run scratch:` lines and the folder of `Assets:` (with or without `/<E>` behind it), which needs no line.
    A folder that another project of this user names too is left out: numbers repeat between projects, so whose E-NNNN lies there is not known."""
    import sites
    _, block = sites.mine()
    out = []
    for ln in block or []:
        if m := re.match(r"^\s*-\s*Run scratch:\s*(.+?)\s*$", ln):
            x = [v.strip() for v in re.split(r"\s::(?:\s|$)", m.group(1))]
            if len(x) > 1 and x[0] and x[1]:
                out.append((x[0], [g.rstrip(",") for g in x[1].split()], m.group(1)))
    for ln in block or []:
        if (m := ASSETS.match(ln)) and not any(rt == "bash -c" and f"{m.group(1)}/E-*" in g for rt, g, _ in out):
            out.append(("bash -c", [f"{m.group(1)}/E-*"], f"bash -c :: {m.group(1)}/E-* :: (Assets)"))
    others = "\n".join(f.read_text(errors="replace") for root in roots()[1:] if (f := Path(root, "process/sites.md")).is_file())
    theirs = {m.group(1) for ln in others.splitlines() if (m := ASSETS.match(ln))}
    mine = lambda g: g.rsplit("/", 1)[0] not in theirs and not re.search(re.escape(g.rsplit("/", 1)[0]) + r"/(E-|<E>)", others)
    return [(rt, gs, ln) for rt, g, ln in out if (gs := [x for x in g if mine(x)])]


def temp_list(route: str, globs: list, ids: set, timeout: int = 1800) -> list:
    """[(path, "recent" | "foreign" | "", KB)] of what lies in the storage folders of these investigations, keep/ left out. Raises when the place was not looked through."""
    import shlex
    r = subprocess.run(shlex.split(route) + [f"env OK={shlex.quote(' '.join(sorted(ids)))} bash -s -- " + " ".join(shlex.quote(g) for g in globs)],
                       input=TEMP_LIST, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise OSError(f"rc {r.returncode} {r.stderr.strip()[-200:]}")
    return [(a, b, int(c)) for a, b, c in (ln.split("\t") for ln in r.stdout.splitlines() if ln.count("\t") == 2)]


def going(e: str) -> list:
    """For `lab.py close`: what goes a day later, largest first, and folders of this investigation that no route reaches."""
    out, tot, rows = [], 0, []
    for route, globs, _ in places():
        if route.startswith("srun"):                       # minutes to start; mostly the folders of another route, as another account
            if not any(set(globs) <= set(g) for x, g, _ in places() if not x.startswith("srun")):
                out.append(f"  not listed, but it goes too: {' '.join(globs)}")
            continue
        try:
            rows += temp_list(route, globs, {e}, 90)
        except (OSError, subprocess.TimeoutExpired) as x:
            out.append(f"  not listed, but it goes too: {' '.join(globs)} ({type(x).__name__})")
    rows = sorted({p: k for p, _, k in rows}.items(), key=lambda x: -x[1])
    for p, k in rows[:15]:
        out.append(f"  {k / 1048576:.2f} GB  {p}")
    if len(rows) > 15:
        out.append(f"  and {len(rows) - 15} smaller, {sum(k for _, k in rows[15:]) / 1048576:.2f} GB together")
    known, root = {g.rsplit("/", 2)[-2] for _, gs, _ in places() for g in gs}, str(Path.cwd())       # by its last name: a container calls the same place otherwise
    said = {m.group(1) for f in [*Path("experiments", e).glob("code/**/*"), *Path("experiments", e).glob("runs/*/cmd.txt")]
            if f.suffix in (".py", ".sh", ".txt", ".sbatch", ".yaml") and f.is_file() and f.stat().st_size < 1_000_000
            for m in re.finditer(rf"(/[\w./-]+)/{e}(?![0-9])", f.read_text(errors="replace"))}
    for p in sorted(p for p in said if Path(p).name not in known and not p.startswith(root) and not p.endswith("/experiments")):
        out.append(f"  NO ROUTE: {p}/{e} is named in its code and no line of process/sites.md cleans that place: delete it now, or give the place a `Run scratch:` line")
    return out


def temp_sweep(route: str, globs: list, live: list, rows_kept: list, wanted) -> str:
    """Removes what lies in the storage folders of closed investigations whose storage is temporary, a day after the close. '' when there is none."""
    import shlex
    import lab
    day = {}
    for o in lab.jsonl(Path("knowledge/outcomes.jsonl")):
        if not o.get("amends"):
            try:
                day[o.get("exp")] = time.mktime(time.strptime(str(o.get("date"))[:16], "%Y-%m-%d %H:%M"))
            except ValueError:
                pass
    ids = {e for e in temporary() & set(day) if time.time() - day[e] > 86400}
    if not ids:
        return ""
    try:
        rows = temp_list(route, globs, ids)
    except (OSError, subprocess.TimeoutExpired) as x:
        return f"temporary storage {route}: failed to look ({str(x)[:200]}); nothing removed"
    held = {}                                              # folder -> what of it a live run or a keep row names ("" = all of it)
    for n in live:                                         # commands
        for m in re.finditer(r"/(E-\d+[^/\s'\"]*)(?:/([^/\s'\"]*))?", n):
            held.setdefault(m.group(1), set()).add(m.group(2) or "")
    for n in rows_kept:                                    # paths, spaces and all
        if m := re.search(r"/(E-\d+[^/]*)(?:/([^/]*))?", n):
            held.setdefault(m.group(1), set()).add(m.group(2) or "")
    go, kept, kb = [], {}, 0
    for p, state, k in rows:
        q = Path(p)
        e = re.match(r"E-\d+", q.parent.name).group(0)
        h = held.get(q.parent.name, set())
        why = ("check owed" if lab.pending(Path("experiments") / e) else "named by a live run or kept" if "" in h or q.name in h
               else "named by an open investigation" if wanted(str(q.parent.parent / e), False, True) else {"recent": "changed in 24 h", "foreign": "of another account"}.get(state, ""))
        if why:
            kept[why] = kept.get(why, 0) + k
        else:
            go.append((p, k))
    if go:
        u = subprocess.run([sys.executable, str(HERE / "unused.py"), "--ssh", route, *[x for x, _ in go]], capture_output=True, text=True, timeout=300 + 60 * len(go))
        busy = set(re.findall(r"^in use: (.+?) \(", u.stdout, re.M))
        if u.returncode and not busy or "check failed" in u.stdout:
            busy = {x for x, _ in go}
        kept.update({"in use there": sum(k for x, k in go if x in busy)} if busy else {})
        go = [(x, k) for x, k in go if x not in busy]
    if go:
        d = subprocess.run(shlex.split(route) + [tz() + " bash -s -- " + " ".join(shlex.quote(x) for x, _ in go)], input=TEMP_REMOVE, capture_output=True, text=True, timeout=3600)
        if d.returncode:
            kept[f"failed to remove (rc {d.returncode})"] = sum(k for _, k in go)
        else:
            kb = sum(k for x, k in go if f"changed: {x}" not in d.stdout.splitlines())
    return f"temporary storage {route}: {kb / 1048576:.1f} GB of {len(ids)} closed investigations removed; stays " + (", ".join(f"{k / 1048576:.1f} GB {w}" for w, k in sorted(kept.items())) or "none")


def roots() -> list:
    """This project and every other registered one of this user (scripts/wake.py), for what they read of each other's files."""
    sys.path.insert(0, str(HERE))
    import wake
    return list(dict.fromkeys([str(Path.cwd().resolve()), *(str(Path(r).resolve()) for r in wake.roots() if Path(r, "experiments").is_dir())]))


def finished(root: str = ".") -> tuple:
    """(closed, old) investigations of a project: with a closing outcomes row, and all of the process before the lab: numbered below its first
    notebook and without one. That process ended with neither row nor end times, so its investigations looked open and its runs live for ever
    (12-27: 463 of them held every file they named)."""
    f = Path(root, "knowledge/outcomes.jsonl")
    rows = [json.loads(x) for x in (f.read_text(errors="replace").splitlines() if f.is_file() else []) if x.startswith("{")]
    ids = {int(d.name[2:]): (d / "log.md").is_file() for d in Path(root, "experiments").glob("E-*") if d.name[2:].isdigit()}
    first = min((n for n, log in ids.items() if log), default=0)
    shut = {o.get("exp") for o in rows if not o.get("amends")}
    return shut, {f"E-{n:04d}" for n in ids if n < first}


def reads(old: bool = False) -> list:
    """[(this project?, code and commands, notebooks and plans)] of the open investigations of every project of this user. A closed investigation's
    folder is still in use when an open one names it (12-23: E-0121 scored on the files of the closed E-0086; nobody had written a keep row).
    old: those of the process before the lab count as open (what removes whole folders)."""
    here, out = str(Path.cwd().resolve()), []
    for root in roots():
        shut, past = finished(root)
        shut = shut if old else shut | past
        code, rest = [], []
        for d in Path(root, "experiments").glob("E-*"):
            if d.name in shut:
                continue
            for f in [*d.glob("code/**/*"), *d.glob("runs/*/cmd.txt"), *d.glob("*.md"), *d.glob("*.sh"), *d.glob("*.py")]:
                if f.suffix in (".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".sbatch", ".toml", ".cfg") and f.is_file() and f.stat().st_size < (
                        100_000 if f.suffix == ".json" else 3_000_000):
                    (rest if f.suffix == ".md" else code).append(f.read_text(errors="replace"))
        f = Path(root, "process/keep.jsonl")
        rest += [x for x in (f.read_text(errors="replace").splitlines() if f.is_file() and root != here else []) if '"released"' not in x]
        out.append((root == here, "\n".join(code), "\n".join(rest)))
    return out


def named(path: str, texts: list, temp: bool = False) -> bool:
    """`<parent>/<name>` anywhere; its name alone in this project's code, or beside the parent's in another's (paths are often put together from
    parts; numbers repeat between projects). temp: what is named under its keep/ does not hold the rest."""
    p = Path(path)
    end = r"(?![A-Za-z0-9]|/keep(?:[/\s'\"`),;]|$)|/runs/)" if temp else r"(?![A-Za-z0-9])"
    if temp:                                           # its records in the project are not its storage
        texts = [(here, code.replace("experiments/E-", "experiments/"), rest.replace("experiments/E-", "experiments/")) for here, code, rest in texts]
    name, both = re.compile(re.escape(p.name) + end), re.compile(re.escape(f"{p.parent.name}/{p.name}") + end)
    return any(both.search(code) or both.search(rest) or name.search(code) and (here or p.parent.name in code) for here, code, rest in texts)


def room() -> list:
    """[(mount, GB left, GB it must keep)] of this user's quota on each disk this project uses (its root, the `Assets:` and `Run scratch:` places of this site's block): df shows
    a shared disk half empty while the quota is full (12-23: seven jobs died writing). Must keep: 2.5 % of the quota, at most 50 GB; 1 % on the disk of the root, which takes records only."""
    try:
        out = subprocess.run(["quota", "-w"], capture_output=True, text=True, timeout=20).stdout
        mounts = {ln.split()[0]: ln.split()[1] for ln in Path("/proc/mounts").read_text().splitlines()}
        import sites
        text = "\n".join([str(Path.cwd().resolve())] + [ln.split("::", 1)[-1] for ln in sites.mine()[1] or [] if re.match(r"\s*-\s*(Assets|Run scratch):", ln)])
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return []
    got = []
    for ln in out.splitlines():
        x = ln.split()
        m = mounts.get(x[0]) if x else None
        if not m or len(x) < 4 or not re.fullmatch(r"\d+\*?", x[1]) or not x[3].isdigit() or not re.search(re.escape(m.rstrip("/")) + r"(/|\s|$)", text, re.M):
            continue
        cap = int(x[3]) or int(x[2])
        if cap:
            root = str(Path.cwd().resolve()).startswith(m.rstrip("/") + "/")
            got.append((m, (cap - int(x[1].rstrip("*"))) / 1048576, min(50.0, cap * (0.01 if root else 0.025) / 1048576)))
    return got


def scratch_start() -> str:
    """The sweep runs on its own, never inside the check's time (12-21: subset's first sweep over 38 folders on gs11 hit the check's
    380 s and was cut); one at a time (process/scratch.lock, taken by the sweep); returns the last finished sweep's lines."""
    f = Path("process/scratch.txt")
    try:
        block = __import__("sites").mine()[1] or []
    except Exception:                                  # noqa: BLE001
        block = []
    if any(re.match(r"^\s*-\s*Run scratch:", ln) for ln in block):
        subprocess.Popen([sys.executable, str(HERE / "hourly.py"), "--scratch"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    return f.read_text(errors="replace") if f.is_file() else ""


def scratch() -> int:
    """Run-host scratch (user 12-21: the hourly check removes temporary files where the runs are too; since cron on the login node owns
    the check, gs14 /SSD filled to 98 %). Each `- Run scratch: <route> :: <glob>...` line of this site's block in process/sites.md
    (route: the command that reaches the host or container, e.g. `ssh gs14 docker exec -i box`; each glob names E-* folders) is
    listed there; a folder is removed only when its investigation is closed (`finished`) with no check owed, no run of any investigation is live
    or names it, no open investigation names it (`reads`), process/keep.jsonl does not keep it, nothing under it changed in 24 h and unused.py finds
    it unused there. A third part, `:: <file names>...` (kinds the user approved, e.g. model-*.safetensors), removes only the files of 50 MB and
    more with such a name and writes them down in the folder: for shared disks, where the folder also holds records (route `bash -c`; files a container wrote as root need a route that is root there).
    Fails closed: an unreachable host or an unknown folder stays. One line per route: removed, freed, kept. The one owner of investigations'
    files (those whose log.md says `- Storage:`, opened from 12-28: `temp_sweep`, everything in their folders but keep/, the file names of a line not asked: user 12-28, 530 GB
    had been deleted by hand because each new kind of file waited for somebody to register it); a project's own process/site_cleanup.sh is left with its machine's temporary files (12-23: those scripts asked for a report.md no lab
    investigation has, so nothing closed since 12-20 was ever removed)."""
    import shlex
    sys.path.insert(0, str(HERE))
    import lab
    import sites
    import fcntl
    _, block = sites.mine()
    decl = [m.group(1) for ln in block or [] if (m := re.match(r"^\s*-\s*Run scratch:\s*(.+?)\s*$", ln))]
    temp = {ln: (route, globs) for route, globs, ln in places()}
    decl += [ln for ln in temp if ln not in decl]          # the folder of `Assets:`
    if not decl:
        return 0
    lock = open("process/scratch.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                       # a sweep still runs
    report = []
    print = lambda s: report.append(s)                 # noqa: A001  the result goes to process/scratch.txt
    closed, old = finished()
    fresh = temporary()
    f = Path("process/scratch.txt")
    before = f.read_text(errors="replace").splitlines() if f.is_file() else []
    names, past, live = [], [], []                               # paths named by a live run of any investigation, or kept; past: by a run of the process before the lab
    for d in Path("experiments").glob("E-*"):
        for x in lab.runs(d).values():
            st = lab.run_state(x)[0]
            if st == "live" and d.name not in old:
                live.append(str(x.get("cmd", "")))
            if st != "ended":                          # one of the old process is over with it: it holds a whole folder only
                (past if d.name in old else names).extend([str(x.get(k, "")) for k in ("cmd", "log", "end_file")])
    def lapsed(r: dict) -> bool:                       # kept "until E-1 (and E-2) close", and they have: nobody wrote the release
        u = str(r.get("until", "")).strip()
        return bool(re.fullmatch(r"E-\d+(?:(?:, | and )E-\d+)* close[sd]?", u)) and set(re.findall(r"E-\d+", u)) <= closed | old
    kept_ = [str(r.get("path", "")) for r in lab.jsonl(Path("process/keep.jsonl")) if "released" not in r and not lapsed(r)]
    names += kept_
    texts: dict = {}

    def wanted(path: str, whole: bool, part: bool = False) -> bool:        # read once, and only when something could go
        if whole not in texts:
            try:
                texts[whole] = reads(whole)
            except (OSError, ValueError) as e:         # what is read is not known: nothing goes
                print(f"run scratch: failed to read the open investigations ({type(e).__name__}); nothing removed")
                texts[whole] = None
        return texts[whole] is None or named(path, texts[whole], part)
    for spec in decl:
        route, globs, files = ([x.strip() for x in re.split(r"\s::(?:\s|$)", spec)] + ["", ""])[:3]
        globs, files = [g.rstrip(",") for g in globs.split()], files.split()
        label = f"run scratch {route}{' (' + ' '.join(files) + ')' if files else ''}: "
        # a shared disk once a day (12-24: a network disk lists ~100 files a second, the walk took 26 minutes of every hour); each hour while the
        # quota is short, and the next hour after a check that could not be made. The stamp names the whole line: two lines may differ in folders only.
        key = format(zlib.crc32(spec.encode()), "08x")
        last = next((ln for ln in before if files and (m := re.search(rf"\[swept (\S+ \S+) {key}\]$", ln))
                     and time.time() - time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M")) < 23.5 * 3600), "")
        if last and not any(left < 2 * need for _, left, need in room()):
            print(last)
            continue
        said = temp_sweep(*temp[spec], live, kept_, wanted) if spec in temp else ""
        if said:
            print(said)
        if files == ["(Assets)"]:
            print(f"temporary storage of {' '.join(globs)}" + (time.strftime(f" [swept %Y-%m-%d %H:%M {key}]") if "failed" not in said and None not in texts.values() else ": not looked through"))
            continue
        listing = [(f"OK={shlex.quote(' '.join(sorted((closed | old) - fresh)))} " if files else "") + "bash -s -- " + " ".join(shlex.quote(g) for g in ([str(len(files)), *files] if files else []) + globs)]
        if not route or not globs:
            print(f"run scratch: unreadable line `{spec}` (`<route> :: <glob>...`)")
            continue
        try:
            r = subprocess.run(shlex.split(route) + listing, input=LARGE_LIST if files else SCRATCH_LIST, capture_output=True, text=True, timeout=1800)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"run scratch {route}: not reached ({type(e).__name__}); nothing removed")
            continue
        if r.returncode and re.search(r"container \S+ is not running|No such container", r.stderr):   # a stopped (paused) site:
            print(f"run scratch {route}: container stopped, nothing to sweep")                     # nothing writes there, no failure
            continue
        if r.returncode:
            err = [x.strip() for x in r.stderr.splitlines() if x.strip() and not re.match(r"slurmstepd\S*: error: (Unable to create|Setting) TMPDIR", x)]
            print(f"run scratch {route}: not reached (rc {r.returncode} {' '.join(err)[:200]}); nothing removed"
                  + (" (137 = killed: some clusters end a container whose name does not start with the user's: `docker run --name <user>_...`, top of templates/sites.md)"
                     if r.returncode == 137 and "docker run" in route else ""))
            continue
        by = names if files else names + past
        go, kept, held, kb, foreign, whole = [], {}, 0, 0, [], True
        for ln in r.stdout.splitlines():
            path, recent, size = (ln.split("\t") + ["", "", "0"])[:3]
            m = re.match(r"(E-\d+)", Path(path).name)
            e = m.group(1) if m else ""
            if e in fresh:                             # temp_sweep's
                continue
            why = ("not an investigation" if not e else "finished before the lab, without a closing row" if e in old - closed else "open" if e not in closed
                   else "check owed" if (Path("experiments") / e).is_dir() and lab.pending(Path("experiments") / e)
                   else "named by a live run or kept" if any(n and (path in n or n.rstrip("/") in path) for n in by if len(n) > 8)
                   or any(re.search(re.escape("/".join(Path(path).parts[-2:])) + r"(?!\d)", n) for n in by)      # the same folder under another mount
                   else "named by an open investigation" if recent != "recent" and wanted(path, not files)
                   else "of another account" if recent == "foreign" else "changed in 24 h" if recent else "")
            if why == "of another account":
                foreign.append(int(size))
            if why:
                kept[why] = kept.get(why, 0) + 1
                held += int(size) if size.isdigit() and why != "open" else 0
            else:
                go.append((path, int(size) if size.isdigit() else 0))
        removed = 0
        if go:                                         # one in-use check and one remove for all of them
            u = subprocess.run([sys.executable, str(HERE / "unused.py"), "--ssh", route, *[x for x, _ in go]], capture_output=True,
                               text=True, timeout=300 + 60 * len(go))
            busy = set(re.findall(r"^in use: (\S+)", u.stdout, re.M))
            if u.returncode and not busy or "check failed" in u.stdout:
                busy, whole = {x for x, _ in go}, False
            free = [(x, s) for x, s in go if x.rstrip("/") not in busy]
            if len(free) < len(go):
                kept["in use there"] = len(go) - len(free)
            if free:
                what = " ".join(shlex.quote(x) for x, _ in free)
                d = subprocess.run(shlex.split(route) + [f"DO=remove {tz()} bash -s -- " + " ".join(shlex.quote(x) for x in [str(len(files)), *files]) + " " + what if files
                                                         else "rm -rf -- " + what], input=LARGE_LIST if files else "", capture_output=True, text=True, timeout=3600)
                if d.returncode:
                    kept["remove failed (rc %d)" % d.returncode] = len(free)
                else:
                    removed, kb = len(free), sum(s for _, s in free)
        print(f"{label}{removed} removed, {kb / 1048576:.1f} GB freed; kept "
              + (", ".join(f"{n} {w}" for w, n in sorted(kept.items())) or "none")
              + (f"; {held / 1048576:.1f} GB of finished investigations stay" if held >= 104858 else "")
              + (f"; NOT removable by this route: {sum(foreign) / 1048576:.1f} GB of closed investigations, written by another account (a route that "
                 "is that account: top of the template's templates/sites.md)" if foreign else "")
              + (time.strftime(f" [swept %Y-%m-%d %H:%M {key}]") if files and whole and None not in texts.values() and "failed" not in said and not any("failed" in w for w in kept) else ""))
    Path("process/scratch.tmp").write_text(f"{time.strftime('%Y-%m-%d %H:%M')}\n" + "".join(x + "\n" for x in report))
    os.replace("process/scratch.tmp", "process/scratch.txt")
    return 0


NEEDS_ACT = re.compile(r"^(NO GPU PROBE|GPU PROBE FAILED|BLOCKED|KIT BEHIND)")     # the lines of watch.py --lanes the check carries


def idle_line() -> list:
    """Lab: open investigations and nothing of theirs runs or is called for an hour -> one IDLE line for the lead and one per track with a session, the same text for the whole idle
    episode (told once); a launch drops it (lab.run). 12-21: two projects sat 3 h with ended runs unread and GPUs free."""
    sys.path.insert(0, str(HERE))
    import lab
    closed = lab.closed_exps()
    opened = [d for d in sorted(Path("experiments").glob("E-*")) if d.name not in closed and (d / "log.md").is_file()
              and "(lab investigation)" in (d / "log.md").read_text(errors="replace")[:200]]
    calls = Path("process/calls_running.txt").read_text(errors="replace") if Path("process/calls_running.txt").is_file() else ""
    calls = [ln for ln in calls.splitlines() if ln.split() and (k := ln.split()[0].split("@")[0]).isdigit() and lab.alive(k)]
    h, out = lab.hook(), []
    for t in ("", *h.tracks(".")):                          # the lead's and each track's apart: one at work does not hide that the other stands still
        mine = [d for d in opened if lab.track_of(d.name) == t]
        if not mine or t and not h.lives(h.lease(h.track_file(".", t))):
            continue
        if any(lab.run_state(x)[0] == "live" for d in mine for x in lab.runs(d).values()):
            continue
        whose = [lab.track_of(m.group(0)) if (m := re.search(r"E-\d+", ln)) else lab.prior_track(m.group(1)) if (m := re.search(r"lab-prior-new-(k\d+)", ln)) else "" for ln in calls]
        if t in whose:
            continue
        marks = [f.stat().st_mtime for d in mine for pat in ("jobs.jsonl", "partner/p*.md", "ideas/*/*/answer.md") for f in d.glob(pat)]
        since = max(marks or [max((d / "log.md").stat().st_mtime for d in mine)])
        if time.time() - since >= 3600:
            out.append(f"IDLE {f'[track {t}] ' if t else ''}since {time.strftime('%m-%d %H:%M', time.localtime(since))}: open {', '.join(d.name for d in mine)}; nothing of "
                       f"theirs runs or is called: start the next step, or write in the notebook what it waits for")
    return out


def spare(probe: str, idle: list) -> list:
    """Cards of our own servers free for an hour while other work runs (idle_line speaks only when nothing does): one line per server and episode, the
    same words while it lasts (told once), from the lines of the look every hourly check makes (scripts/gpus.py). subset 12-26: three of four cards stood empty for
    seven hours beside one run, eight jobs waited in Slurm. And runs in line for a card for 6 h."""
    import lab
    f, now = Path("process/gpus.json"), time.time()
    try:
        was = json.loads(f.read_text())
    except (OSError, ValueError):
        was = {}
    free: dict = {}
    for h, i in re.findall(r"^idle ([\w.-]+):(\d+) \(free\)$", probe, re.M):
        free.setdefault(h, []).append(i)
    closed, wait, out = lab.closed_exps(), {}, []
    opened = [d for d in sorted(Path("experiments").glob("E-*")) if d.name not in closed and (d / "log.md").is_file()]
    for d in opened:
        for rid, x in lab.runs(d).items():
            if lab.run_state(x)[0] != "live":
                continue
            r = d / "runs" / rid.rsplit("-", 1)[1]
            try:
                n = sum(k.get("state") == "PENDING" for k in json.loads((r / "slurm.json").read_text()).values())
            except (OSError, ValueError, AttributeError):
                n = 0
            if n:
                wait[rid] = n
            t = (r / "log.txt").read_text(errors="replace")[:4000] if x.get("on") and (r / "log.txt").is_file() else ""
            if (m := re.search(r"^QUEUED (\S+) (\d+)$", t, re.M)) and not re.search(r"^START \d", t, re.M) and now - int(m.group(2)) > 6 * 3600:
                out.append(f"GPU WAIT {rid} in line for {m.group(1)} since {time.strftime('%m-%d %H:%M', time.localtime(int(m.group(2))))}: let it wait, or, while {r / 'log.txt'} "
                           f"still has no START line, withdraw it (kill -- -{x.get('pid')}) and start it elsewhere")
    state = {}
    for h in {*free, *was}:
        o = was.get(h, {})
        if h not in free:
            if f"{h} not reached" in probe:
                state[h] = o                                  # not seen this time: nothing is known, nothing begins anew
                out += [o["line"]] if o.get("line") else []
            continue
        since = {i: (o.get("free") or {}).get(i, now) for i in free[h]}
        long = [i for i in free[h] if now - since[i] >= 3300]
        ln = o.get("line", "")
        if ln and not set(re.findall(r"\d+", ln.split(": ", 1)[1].split(" free since")[0])) & set(free[h]):
            ln = ""                                           # every card it names is in use again
        if long and not ln and opened and not any(x.startswith("IDLE since") for x in idle):
            ln = (f"IDLE GPUs {h}: {', '.join(long)} free since {time.strftime('%m-%d %H:%M', time.localtime(min(since[i] for i in long)))} while other work runs"
                  + (f"; waiting in Slurm: {', '.join(f'{r} ({n} job' + ('s' if n > 1 else '') + ')' for r, n in wait.items())}" if wait else "")
                  + f": look now (python3 scripts/gpus.py), start what is ready there (`--on {h}`), take back a waiting job that fits there, or write in the notebook what keeps them free; never more seeds or settings to fill them")
        state[h] = {"free": since, **({"line": ln} if ln else {})}
        out += [ln] if ln else []
    try:
        f.write_text(json.dumps(state) + "\n")
    except OSError:
        pass
    return out


MAINT_FAIL = re.compile(r"^(maint: (.+?) failed|(PUSH|COMMIT|GIT) FAILED|run scratch (\S+).*not reached)")


def lasting(found: list) -> list:
    """A maintenance failure is retried by the next hourly check and wakes nobody (12-21: researchers spent turns rerunning the check
    for inbox and git timeouts); one that lasts 6 h becomes one MAINT act line (its since-time fixed: told once). Kept in
    process/maint_fail.json, cleared when the failure is gone."""
    f = Path("process/maint_fail.json")
    try:
        old = json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        old = {}
    keys = {}
    for ln in found:
        m = MAINT_FAIL.match(ln)
        if m:
            keys[m.group(2) or m.group(3) or m.group(4) or m.group(1)] = ln
    now_ = {k: old.get(k, time.time()) for k in keys}
    try:
        f.write_text(json.dumps(now_) + "\n")
    except OSError:
        pass
    return [f"MAINT {k} failing since {time.strftime('%m-%d %H:%M', time.localtime(s))}: {keys[k]}"
            for k, s in now_.items() if time.time() - s >= 6 * 3600]


def check() -> int:
    """The parts of the hourly check, each with its own timeout (one that fails says so and is retried next hour), then maintain()."""
    py, lines, t0 = sys.executable, [], time.time()
    left = lambda: max(20, int(380 - (time.time() - t0)))           # wake.py gives this check 420 s
    def part(name, cmd, timeout):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=min(timeout, left()))
            return r.stdout
        except (OSError, subprocess.TimeoutExpired) as e:
            lines.append(f"maint: {name} failed ({type(e).__name__}), retried next hour")   # no act (12-21): MAINT only if it lasts
            return ""
    kr = Path("process/kit_rules.md")
    if kr.is_file():                                                 # CLAUDE.md lines the kit sync changed: said once, then kept aside
        lines.append(f"KIT RULES: the kit changed {len(kr.read_text(errors='replace').splitlines())} line(s) of CLAUDE.md; they hold from now "
                     "on: read process/kit_rules.told.md")
        with open("process/kit_rules.told.md", "a") as f:
            f.write(kr.read_text(errors="replace"))
        kr.unlink()
    todo = Path("process/kit_todo.md")
    t = todo.read_text(errors="replace").strip() if todo.exists() else ""
    for x in re.split(r"\n(?=- )", t) if t else []:                      # one line a step, whole: a step held at the top never hides a newer one (actquant 12-26)
        lines.append(f"KIT TO DO: {' '.join(x.split())} (process/kit_todo.md: do it, then delete its line)")
    for x in part("job outputs", [py, str(Path(__file__).resolve().parent / "slurm/disk.py"), "ensure"], 60).splitlines():       # the collector ended with its machine
        lines.append(f"MAINT {x}")
    cl = cleanup_script()
    if cl and "unused.py" in Path(cl).read_text(errors="replace"):
        part("cleanup", ["bash", cl], 120)
    elif cl:
        lines.append(f"CLEANUP NOT RUN: {cl} deletes without scripts/unused.py")
    lines += [ln for ln in scratch_start().splitlines() if "not reached" in ln or "unreadable" in ln or "failed" in ln]
    part("run ends (watch.py --reconcile: the one writer of end rows)", [py, str(HERE / "watch.py"), "--reconcile"], 120)
    probe = out = part("GPU checker and lanes", [py, str(HERE / "watch.py"), "--lanes"], 150)
    lines += [ln for ln in out.splitlines() if NEEDS_ACT.search(ln)]
    sys.path.insert(0, str(HERE))
    import gpus
    import shutil as sh
    gpu = gpu_line(out, gpus.queue_free(dict.fromkeys(re.findall(r"^(?:busy|idle) shared:(\S+)", out, re.M))) if sh.which("sinfo") else None)
    try:
        import shutil
        u = shutil.disk_usage(".")
        if u.used / u.total > 0.9:
            lines.insert(0, f"storage over 90 % at {Path.cwd()}: handle it before anything else starts")
    except OSError:
        pass
    sys.path.insert(0, str(HERE))
    for m, left_, keep_ in room():                       # the same words every hour: told once
        if left_ < 2 * keep_:
            lines.insert(0, f"storage: less than {2 * keep_:g} GB of your quota is left on {m} (`quota -s`): free some before big outputs; under {keep_:g} GB no GPU run starts")
    import lab
    out = part("research review", [py, str(HERE / "review.py"), "tick"], 240) + part("reviews owed", [py, str(HERE / "review.py"), "owed"], 30)
    lines += [ln for ln in out.splitlines() if ln.startswith("REVIEW ")]
    out = part("inbox", [py, str(HERE / "issue.py"), "list"], 60) if not __import__("os").environ.get("KIT_NO_INBOX") else ""
    lines += [f"INBOX {ln}" for ln in out.splitlines() if ln.strip()]
    lines += [ln for ln in part("checks owed", [py, str(HERE / "lab.py"), "pending"], 60).splitlines() if ln.startswith("CHECK ")]
    lines += lab.recent_ends(3) + lab.idle_gpus() + (idle := idle_line()) + spare(probe, idle) + lab.told()
    return maintain(lines, gpu)


def gpu_line(probe: str, free: dict | None = None) -> str:
    """The GPU part of the hourly status, from the probe the check already ran (watch.py --lanes; templates/site_status.example.sh):
    per server or queue the lanes seen busy / idle, a queue's `(k of n)` as use of our allowance and beside it the
    cards no job holds there now (`free`, gpus.queue_free: the allowance alone was read as free cards, 12-29); what the probe does not report is said, never guessed."""
    per, ids = {}, {}
    for ln in probe.splitlines():
        m = re.match(r"(busy|idle) (\S+)(.*)", ln.strip())
        if not m:
            continue
        k, lane, rest = m.groups()
        g = lane if lane.startswith("shared:") else lane.rsplit(":", 1)[0]
        q = re.search(r"\((\d+) of (\d+)\)", rest)
        b, i, h = per.get(g, (0, 0, 0))
        stuck = k == "idle" and re.search(r"memory held|hung", rest) is not None
        n = lane.rpartition(":")[2]
        if k == "idle" and not stuck and not q and n.isdigit():
            ids.setdefault(g, []).append(n)
        k_ = (free or {}).get(g[7:], "") if g.startswith("shared:") else ""
        per[g] = (f"미할당 {'미확인' if k_ is None else f'{k_}장'} " if k_ != "" else "") + f"(우리 한도 {q.group(2)} 중 {q.group(1)} 사용)" if q else (b + (k == "busy"), i + (k == "idle" and not stuck), h + stuck)
    if not per:
        return "GPU: 측정 없음 (프로브가 빈/사용 줄을 내지 않음)"
    say = lambda v, g: v if isinstance(v, str) else f"{f'사용 {v[0]} ' if v[0] else ''}빔 {'·'.join(ids[g]) + '번' if len(ids.get(g, [])) == v[1] > 0 else v[1]}{f' 멈춤? {v[2]}' if v[2] else ''}"
    return "GPU: " + ", ".join(f"{g} {say(v, g)}" for g, v in sorted(per.items()))


def unheard(act: list) -> str:
    """'' or one line for the user's status: act lines wait and the owning session gets none (12-25: a researcher sat 14 h in an open window while every
    hourly check wrote to it). From what is there: the lease its watcher renews (process/owner.json), the lines it has given (.told), and the session's
    transcript, which grows while a turn is under way (no watcher runs then). A permission prompt or a question left open says the same: the window needs a look.
    An owner on another host is not judged. First line of status.txt; the hook shows it in the windows of the other projects too."""
    import lab
    try:
        hook = lab.hook()                                 # which lines are act lines and whose, whether the process lives: its own words
    except (OSError, ImportError, AttributeError):
        return ""
    ts = hook.tracks(".")
    st = hook.stand(".")                                  # the track that answers for a lead that is gone: the lead's lines count there
    says = [s for n in ("", *ts) if (s := silent(hook, hook.lease(hook.track_file(".", n) if n else "process/owner.json"), n, [
        x.strip() for x in act if hook.act(x.strip()) and (hook.to(ts, x.strip()) in (n, "*") or n and n == st and hook.to(ts, x.strip()) == "" and not x.startswith(("TOLD", "IDLE since")))]))]
    return f"{hook.QUIET} {'/'.join(Path.cwd().parts[-2:])}: {'; '.join(says)} -> 그 창을 확인해 주세요" if says else ""


def silent(hook, o: dict, track: str, act: list) -> str:
    """One session of unheard(): its lease `o` and the act lines that are its own."""
    import socket
    try:
        host, sid, t = o["host"], o["sid"], float(o["renewed"])
    except (KeyError, TypeError, ValueError):
        return ""
    if host != socket.gethostname().split(".")[0] or time.time() - t < 3600:
        return ""
    if not o.get("start") or hook.born_at(o.get("pid")) != o["start"] or (hook.current(o["pid"]) or sid).split()[0] != sid:
        return ""                                         # the window was closed, or cleared and not spoken to yet: nothing is owed there
    home = Path.home()
    for f in (home / ".claude/projects").glob(f"*/{sid}.jsonl"):
        t = max(t, f.stat().st_mtime)
    if time.time() - t < 3600:
        return ""
    f = home / f".cache/rloop/watch/{host}-{sid}.told"
    told = set(f.read_text(errors="replace").splitlines()) if f.is_file() else set()
    n = sum(1 for x in act if x not in told)
    return f"{time.strftime('%m-%d %H:%M', time.localtime(t))}부터 {f'갈래 {track}의 세션이' if track else 'PI가'} 조용하고 알림 {n}개를 못 받음" if n else ""


def maintain(lines: list, gpu: str = "") -> int:
    """`--maint`: the hourly check, run by scripts/wake.py from cron for every registered project, watched or not (its only owner; user 12-20:
    lab researchers never ran watch.py, so the check inside the wait never ran: no kit from 16:05, records uncommitted). Wakes nobody.
    Besides check()'s parts: the records are committed and pushed (not while git is busy or the researcher has staged changes), and what needs an act goes to process/check_news.txt."""
    out = []
    g = lambda *x, timeout=100: subprocess.run(["git", *x], capture_output=True, text=True, timeout=timeout)
    own = ["process/maint.lock", "process/reconcile.lock", "process/news.lock", "process/decisions.lock", "process/maint_fail.json",
           "process/owner.json", "process/scratch.lock", "process/scratch.txt", "process/scratch.tmp", "process/maint_stamp", "process/check_news.txt", "process/status.txt", "process/gpus.json",
           "process/owner.lock", *map(str, Path("process").glob("track_*.json"))]
    try:
        if g("rev-parse", "--git-dir").returncode == 0:
            gd = g("rev-parse", "--git-dir").stdout.strip()
            if any(Path(gd, x).exists() for x in ("index.lock", "MERGE_HEAD", "rebase-merge", "rebase-apply", "CHERRY_PICK_HEAD")):
                out.append("records not committed this hour: git is busy (lock, merge or rebase)")
            elif g("diff", "--cached", "--quiet").returncode:
                out.append("records not committed this hour: changes are staged (the researcher's own commit in progress)")
            else:
                g("add", "-A", ".")
                if keep := [f for f in ("process/tracks.json", "process/tracks_told.jsonl") if Path(f).is_file()]:
                    g("add", "-f", "--", *keep)           # whose the investigations are: also where the project ignores process/*
                for f in own:
                    g("reset", "-q", "--", f)
                if g("diff", "--cached", "--quiet").returncode:
                    c = g("commit", "-qm", f"records {time.strftime('%Y-%m-%d %H:%M')} (hourly)")
                    out.append("records committed" if c.returncode == 0 else f"COMMIT FAILED: {(c.stderr or c.stdout).strip()[:200]}")
            if g("rev-list", "--count", "@{u}..HEAD").stdout.strip() not in ("", "0"):
                for t in (30, 30, 100):                  # a connection to the remote that hangs is opened anew (12-23: three hours unpushed)
                    try:
                        p = g("push", "-q", timeout=t)
                        break
                    except subprocess.TimeoutExpired:
                        if t == 100:
                            raise
                out.append("pushed" if p.returncode == 0 else f"PUSH FAILED: {(p.stderr or p.stdout).strip()[:200]}")
    except (OSError, subprocess.TimeoutExpired) as e:
        out.append(f"GIT FAILED ({type(e).__name__})")
    act, seen, done = [], set(), []
    for ln in lines:            # what needs an act, once each, reviews first (12-21: the Resume cut the news at 1200 chars; three equal
        if ln in seen:
            continue            # repeated lines and closed INBOX rows pushed the reviews past it
        seen.add(ln)
        if re.match(r"INBOX \S+ \[[^]]*fixed\]", ln):
            done.append(ln.split()[1])
            continue
        act.append(ln)
    if done:
        act.append(f"INBOX fixed, to close after adopting: {' '.join(done)} (python3 scripts/issue.py done <id> --note ...)")
    act += lasting(act + out)
    Path("process").mkdir(exist_ok=True)
    import fcntl
    with open("process/news.lock", "a") as lk:                   # one writer at a time (lab.news, review merges)
        fcntl.flock(lk, fcntl.LOCK_EX)
        f = Path("process/check_news.txt")
        cut = time.time() - 3 * 3600                             # a call's ENDED line (no record to derive it from) stays 3 h
        for ln in (f.read_text(errors="replace").splitlines()[1:] if f.is_file() else []):
            m = re.match(r"ENDED (\d\d-\d\d \d\d:\d\d) ", ln)
            if m and ln not in act and time.mktime(time.strptime(f"{time.strftime('%Y')}-{m.group(1)}", "%Y-%m-%d %H:%M")) > cut:
                act.append(ln)
        order = ("REVIEW", "TOLD", "CHECK ", "KIT RULES", "KIT TO DO", "GPU IDLE", "ENDED", "IDLE", "MAINT")
        act.sort(key=lambda x: next((i for i, k in enumerate(order) if x.startswith(k)), len(order)))
        tmp = Path(f"process/check_news.txt.tmp{os.getpid()}")   # whole or nothing: hooks/status-hook.py reads it at any tool call
        tmp.write_text(f"{time.strftime('%Y-%m-%d %H:%M')} hourly check\n" + "".join(ln + "\n" for ln in act + out))
        os.replace(tmp, f)
    # the hourly status (user 12-21), by script: a hook shows it in the open session (no model turn)
    try:
        b = subprocess.run([sys.executable, str(HERE / "lab.py"), "brief"], capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        b = "lab.py brief failed"
    n = {k: sum(1 for x in act if x.startswith(k) and (k != "REVIEW " or not x.startswith("REVIEW FAILED")))
         for k in ("REVIEW ", "REVIEW FAILED")}
    n["CHECK "] = sum(1 for x in act if x.startswith("CHECK "))
    todo = [f"{t} {n[k]}" for k, t in (("REVIEW ", "답할 리뷰"), ("CHECK ", "답할 검증"), ("REVIEW FAILED", "실패한 리뷰")) if n[k]]
    todo += [f"실패 {sum(1 for x in act + out if 'FAIL' in x and not x.startswith('REVIEW'))}"] if any('FAIL' in x and not x.startswith('REVIEW') for x in act + out) else []
    import lab
    wait = lab.questions()                                       # questions only the user can answer: each whole, newest first
    todo += [f"사용자님 답을 기다리는 질문 {len(wait)}"] if wait else []
    tmp = Path("process/status.txt.tmp")
    q = unheard(act)
    tmp.write_text((q + "\n" if q else "") + f"[{time.strftime('%H:%M')} 매시 점검] {b}\n{gpu or 'GPU: 측정 없음'}\n할 일: {', '.join(todo) or '없음'} (process/check_news.txt)\n"
                   + "".join(f"질문 ({r['t'][5:]}부터{f', 갈래 ' + r['track'] if r.get('track') else ''}): {r['q']}\n" for r in wait))
    tmp.replace("process/status.txt")
    print("\n".join(act + out))
    return 0


def main() -> int:
    if not Path("CHARTER.md").exists():
        print("hourly.py: run it from the project root (no CHARTER.md here)")
        return 1
    if "--scratch" in sys.argv[1:]:
        sys.exit(scratch())
    if "--maint" in sys.argv[1:]:
        return check()
    py = sys.executable
    todo = Path("process/kit_todo.md")
    if todo.exists() and todo.read_text(errors="replace").strip():
        print("=== KIT TO DO (do it, then delete its line in process/kit_todo.md) ===\n" + todo.read_text(errors="replace").strip())
    run("investigations (lab.py status)", [py, str(HERE / "lab.py"), "status"], 60)
    run("GPUs, run ends, tidy (watch.py --lanes)", [py, str(HERE / "watch.py"), "--lanes"], 240)
    run("reviews owed (review.py owed)", [py, str(HERE / "review.py"), "owed"], 30)
    run("checks owed (lab.py pending)", [py, str(HERE / "lab.py"), "pending"], 60)
    run("call slots (slots.py status)", [py, str(HERE / "slots.py"), "status"], 60)
    run("kit issues (issue.py list)", [py, str(HERE / "issue.py"), "list"], 90)
    run("Claude spend, last 24 h (cost.py)", [py, str(HERE / "cost.py"), "--hours", "24"], 180)
    print("=== run-host scratch (sites.md Run scratch; the last sweep) ===\n" + ((Path("process/scratch.txt").read_text(errors="replace").strip()
                                                                              if Path("process/scratch.txt").is_file() else "") or "none yet"))
    run("storage (df)", ["df", "-h", "--output=pcent,avail,target", "."], 30)
    f = Path("process/check_news.txt")
    print("=== the last hourly check (process/check_news.txt) ===\n" + (f.read_text(errors="replace").strip() if f.is_file() else "none yet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
