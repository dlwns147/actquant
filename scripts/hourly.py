#!/usr/bin/env python3
"""The project's hourly check (no decision). scripts/wake.py runs `--maint` from cron for every registered project, its only owner
(user 12-20): the kit update (kit_sync.py ran just before), the site's cleanup, run ends, the GPU probe, the research review, the inbox,
checks owed, idleness; the records committed and pushed; what needs the researcher goes to process/check_news.txt (hooks/status-hook.py
gives it to the project's owning session) and the hourly status to process/status.txt (shown by a hook, no model turn). Wakes nobody.

  python3 scripts/hourly.py --maint    the check (cron, scripts/wake.py)
  python3 scripts/hourly.py --scratch  the run-host scratch sweep (every check starts it detached; sites.md `- Run scratch:` and `- Assets:` lines)
  python3 scripts/hourly.py --storage  what investigations finished before 12-30 left there; with "<what you put aside and why>" the pass is done and it goes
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


# What a finished investigation wrote on a storage is temporary (user 12-28, 12-30): it goes by what lies in its folder, whatever its name. A link is never followed,
# keep/ never touched, and what a keep row names stays alone: the folder it lies in is opened and the rest of it goes. Of the investigations opened without a
# `- Storage:` line (OLD) only the files of LARGE and more go: they never agreed to keep/, and their scores and logs may lie between the builds.
TEMPORARY = "- Storage: "
LARGE = 51200                                          # KB
LOOK = r'''
big=(-type f -size +KBk)
walk() { # <folder of the investigation> <folder> <1: only large files>
  local f=$1 at=$2 old=$3 c rel hit o r k x n own deep
  while IFS= read -r -d '' c; do
    [[ $c == *$'\n'* || $c == *$'\t'* ]] && continue
    rel=${f##*/}${c#"$f"}; hit=; n=${c##*/}; deep=$old
    if [ -d "$c" ] && [ ! -L "$c" ]; then                  # another investigation's folder in this one, and a keep/ at any depth, are held as they are at the top
      [ "$n" = keep ] && hit=kept
      [[ $n =~ ^(E-[0-9]+) && " $OK " != *" ${BASH_REMATCH[1]} "* ]] && hit=kept
      [[ $n =~ ^(E-[0-9]+) ]] && { [ "$hit" ] || hit=inside; [[ " $OLD " == *" ${BASH_REMATCH[1]} "* ]] && deep=1; }          # and by its own rule
      [ "$hit" ] || [ -z "$(find "$c" -xdev -mindepth 1 -type d \( -name keep -o -name 'E-[0-9]*' \) -print -quit 2>/dev/null)" ] || hit=inside
    fi
    while [ "$hit" != kept ]; do                           # a keep row may name it from any investigation's folder on the way down
      while IFS= read -r x; do
        [ -n "$x" ] || continue
        [[ $rel/ == "$x"/* ]] && { hit=kept; break; }
        [[ $x == "$rel"/* ]] && hit=inside
      done <<< "$KEEP"
      [[ $rel =~ /(E-[0-9].*)$ ]] || break
      rel=${rel#*/}; while [[ ! $rel =~ ^E-[0-9] ]]; do rel=${rel#*/}; done
    done
    if [ "$hit" = inside ] && [ -d "$c" ] && [ ! -L "$c" ]; then walk "$f" "$c" "$deep"; continue; fi
    if [ "$hit" ]; then printf '%s\tkept\t%s\t%s\n' "$c" "$(du -skx "$c" 2>/dev/null | cut -f1)" "$f"; continue; fi
    if [ "$old" ]; then
      k=$(find "$c" -xdev "${big[@]}" -printf '%k\n' 2>/dev/null | awk '{n += $1} END {print n+0}'); [ "$k" = 0 ] && continue
      o=$(find "$c" -xdev "${big[@]}" ! -user "$(id -u)" -print -quit 2>&1)
    else k=$(du -skx "$c" 2>/dev/null | cut -f1); o=$(find "$c" -xdev ! -user "$(id -u)" -print -quit 2>&1); fi
    if [ "$(id -u)" = 0 ] && [ -n "$o" ]; then             # root takes what root, this user (ME; the owner of the storage folder) made, nobody else's
      own=$(stat -c %u "${f%/*}")
      o=$(find "$c" -xdev ! -uid 0 ! -uid "${ME:-0}" ! -uid "${own:-0}" -print -quit 2>&1)
    fi
    r=$(find "$c" -mmin -1440 -print -quit 2>&1)           # an error counts as recent
    printf '%s\t%s\t%s\t%s\n' "$c" "$([ -n "$o" ] && echo foreign || echo "${r:+recent}")" "${k:-0}" "$f"
  done < <(find "$at" -mindepth 1 -maxdepth 1 ! \( -path "$f/keep" -o -path "$f/REMOVED_FILES.txt" -o -path "$f/REMOVED_LARGE_FILES.txt" \) -print0)
}
'''.replace("KBk", f"{LARGE - 1}k")
TEMP_LIST = LOOK + r'''
for g in "$@"; do for p in $g; do [ -d "$p" ] && [ ! -L "$p" ] || continue
  [[ ${p##*/} =~ ^(E-[0-9]+)(_.*)?$ ]] || continue
  [ -z "$(find "$p" -xdev -type d ! \( -readable -executable \) -print -quit 2>&1)" ] && s=folder || s=unread
  printf '%s\t%s\t0\t%s\n' "$p" "$s" "$p"                # the place is there, and this one was looked through whole, or not
  [[ " $OK " == *" ${BASH_REMATCH[1]} "* ]] || continue
  old=; [[ " $OLD " == *" ${BASH_REMATCH[1]} "* ]] && old=1
  walk "$p" "$p" "$old"; done; done
'''
TEMP_REMOVE = LOOK + r'''
while [ $# -gt 0 ]; do c=$1; d=$2; shift 2; [ -e "$c" ] || [ -L "$c" ] || continue; [ -L "$d" ] && exit 9
  up=${c%/*}; [ "$(readlink -f -- "$up")" = "$(readlink -f -- "$d")${up#"$d"}" ] || exit 9          # a link on the way down leads out of the folder
  while read -r _ _ _ _ m _; do printf -v m %b "$m"; case "$m/" in "$c"/*) exit 9;; esac; done < /proc/self/mountinfo || exit 9          # something is mounted in it
  [ -z "$(find "$c" -mmin -1440 -print -quit 2>&1)" ] || { echo "changed: $c"; continue; }                        # looked at once more, just before
  old=; rel=/${d##*/}${c#"$d"}
  while [[ $rel =~ /(E-[0-9]+)(.*)$ ]]; do rel=${BASH_REMATCH[2]}; [[ " $OLD " == *" ${BASH_REMATCH[1]} "* ]] && old=1; done
  { date "+# removed %F %H:%M by the hourly check (investigation finished, its storage is temporary): bytes, date, path of the files of $([ "$old" ] && echo 'LMB MB and more; smaller ones stay' || echo '1 MB and more')"
    if [ "$old" ]; then find "$c" -xdev "${big[@]}" -printf '%s\t%TY-%Tm-%Td\t%p\n'; else find "$c" -xdev -type f -size +1023k -printf '%s\t%TY-%Tm-%Td\t%p\n'; fi; } >> "$d/REMOVED_FILES.txt" || exit 9
  if [ "$old" ]; then find "$c" -xdev "${big[@]}" -delete || exit 9; else rm -rf --one-file-system -- "$c" || exit 9; fi; done
'''.replace("LMB MB", f"{LARGE // 1024} MB")


def tz() -> str:
    """This machine's offset for the shell of a route: a container's clock is UTC and needs no zone files for this form (12-28: a removal of 13:02 was written down as 04:02)."""
    m = -time.localtime().tm_gmtoff // 60
    return f"TZ='<LOC>{'-' if m < 0 else ''}{abs(m) // 60}:{abs(m) % 60:02d}'"


def temporary() -> set:
    """The investigations opened with the word that their storage is temporary as a whole (`lab.py new`, from 12-28)."""
    return {f.parent.name for f in Path("experiments").glob("E-*/log.md") if f"\n{TEMPORARY}" in f.read_text(errors="replace").split("## Notebook", 1)[0]}


PASSED = Path("process/storage_pass.json")               # the researcher has put aside what must stay of the investigations opened without that word (`--storage`)


def passes() -> dict:
    """process/storage_pass.json: {"seen": {place: [E-NNNN]} what `--storage` or a close listed there, "passed": the same once the researcher ended the pass, "absent": no folder there then (never passed: one that turns up is
    listed again), "kept": the researcher's words}."""
    try:
        r = json.loads(PASSED.read_text())
    except (OSError, ValueError):
        r = {}
    return {"seen": {}, "passed": {}, "absent": {}, "kept": [], **r}


def listed(spec: str, ids: set, key: str = "seen") -> None:
    """These investigations were looked through at this place (key "passed": and what must stay of them is put aside)."""
    r = passes()
    r[key][spec] = sorted({*r[key].get(spec, []), *ids})
    tmp = PASSED.with_name(f"storage_pass.tmp{os.getpid()}")
    tmp.write_text(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, PASSED)


def closed_at() -> dict:
    """{E-NNNN: when it closed} (0: no date can be found)."""
    import lab
    day = {}
    for o in lab.jsonl(Path("knowledge/outcomes.jsonl")):
        if not o.get("amends"):
            try:
                day[o.get("exp")] = time.mktime(time.strptime(str(o.get("date"))[:16], "%Y-%m-%d %H:%M"))
            except ValueError:
                f = Path("experiments", str(o.get("exp")), "log.md")         # no readable date: its notebook's last change
                day[o.get("exp")] = f.stat().st_mtime if f.is_file() else 0
    return day


HELD = Path("process/storage_held.json")                  # {place: {E-NNNN: {folder: KB}}}: finished investigations whose whole folder something still holds, from each place's last sweep
WHOLE_GB, WHOLE_DAYS = 20, 7


def held_lines() -> list:
    """An act line, anew each week, for a finished investigation held whole: nothing leaves such a folder by itself, however long the one that reads it stays open (a row "until E-0122
    closes" held 574 GB of E-0121 on a full server, 01-01). It asks for the files by name and removes nothing (Codex and Gemini: a row that lapses by itself loses what nobody looked at)."""
    try:
        held = json.loads(HELD.read_text())
    except (OSError, ValueError):
        return []
    at: dict = {}
    for spec in {x for _, _, x in places()} & set(held):
        for e, fs in held[spec].items():
            for f, kb in fs.items():                        # two routes may show one folder under two names
                k = (e, "/".join(Path(f).parts[-2:]))
                at[k] = max(at.get(k, (0, "")), (kb, f))
    day, out = closed_at(), []
    for (e, _), (kb, f) in sorted(at.items(), key=lambda x: -x[1][0]):
        n = int((time.time() - day[e]) / 86400) if day.get(e) else 0
        if kb >= WHOLE_GB * 1048576 and n >= WHOLE_DAYS:
            out.append(f"MAINT storage: {f} is still held whole ({kb / 1048576:.0f} GB), {n // 7} week(s) after {e} closed: put the files that are still read as rows with `\"only\": true` into process/keep.jsonl, "
                       "in place of a row for the whole folder; the next sweep (within a day) removes the rest. Yours to decide, never a question to the user")
    return out


def over(spec: str | None = None) -> tuple:
    """(finished investigations whose storage goes now, those of them opened without the storage line). The second kind counts at a place (spec) only when the researcher was shown
    what it holds there (`passes`): what a later step needs of them was written down nowhere. Without a place: all of them. A closing date that cannot be read never counts as long ago by itself."""
    day = closed_at()
    shut, past = finished()
    new = temporary()
    old = {e for e in (shut | past) - new if e and (t := day.get(e, 1 if e in past else 0)) and time.time() - t > 86400}
    if spec is not None:
        old &= set(passes()["passed"].get(spec, []))
    return {e for e in new & set(day) if day[e] and time.time() - day[e] > 86400} | old, old


def keeps() -> list:
    """What the rows of process/keep.jsonl that still hold name, on any storage: [(E-NNNN[_name]/<path in it>, the row)]. The same place has another name in a container, so its part
    from the investigation's folder on is what counts; a pattern holds the folder it stands in. "Until E-1 (and E-2) close" is over when they have: nobody wrote the release."""
    import lab
    shut, past = finished()
    out = []
    for r in lab.jsonl(Path("process/keep.jsonl")):
        u = str(r.get("until", "")).strip()
        if "released" in r or re.fullmatch(r"E-\d+(?:(?:, | and )E-\d+)* close[sd]?", u) and set(re.findall(r"E-\d+", u)) <= shut | past:
            continue
        p = str(r.get("path", ""))
        if (m := re.search(r"(?:^|/)(E-\d+[^/]*(?:/.*)?)$", p)) and not p.startswith("experiments/"):
            x = m.group(1).rstrip("/")
            out.append((x if not re.search(r"[*?\[]", x) else re.split(r"/?[^/]*[*?\[]", x)[0] or re.match(r"E-\d+", x).group(0), r))
    return out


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
    theirs = {Path(x).name for x in theirs}                  # by its last name: a container calls the same place otherwise
    mine = lambda g: Path(g).parent.name not in theirs and not re.search("/" + re.escape(Path(g).parent.name) + r"/(E-|<E>)", others)
    return [(rt, gs, ln) for rt, g, ln in out if (gs := [x for x in g if mine(x)])]


def temp_list(route: str, globs: list, ids: set, timeout: int = 1800, old: set = frozenset()) -> list:
    """[(path, "kept" | "recent" | "foreign" | "" | "folder" (an investigation's folder itself, of any; "unread": a part of it cannot be opened), KB, the investigation's folder)] of what lies in the storage folders of these investigations, keep/ left out. Raises when the
    place was not looked through."""
    import shlex
    env = f"ME={os.getuid()} OK={shlex.quote(' '.join(sorted(ids)))} OLD={shlex.quote(' '.join(sorted(old)))} KEEP={shlex.quote(chr(10).join(x for x, _ in keeps()))}"
    r = subprocess.run(shlex.split(route) + [f"env {env} bash -s -- " + " ".join(shlex.quote(g) for g in globs)],
                       input=TEMP_LIST, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        err = [x.strip() for x in r.stderr.splitlines() if x.strip() and not re.match(r"slurmstepd\S*: error: (Unable to create|Setting) TMPDIR", x)]
        raise OSError(f"rc {r.returncode} {' '.join(err)[-200:]}")
    return [(a, b, int(c or 0), d) for a, b, c, d in (ln.split("\t") for ln in r.stdout.splitlines() if ln.count("\t") == 3)]


def going(e: str) -> list:
    """For `lab.py close`: what goes a day later, largest first, and folders of this investigation that no route reaches."""
    out, rows, before = [], [], e not in temporary()         # before the rule: a place counts as passed when it is listed here, the others wait for `--storage`
    goes_ = "not listed; it waits for `hourly.py --storage`" if before else "not listed, but it goes too"
    for route, globs, spec in places():
        if route.startswith("srun"):                       # minutes to start; mostly the folders of another route, as another account
            if not any(set(globs) <= set(g) for x, g, _ in places() if not x.startswith("srun")):
                out.append(f"  {goes_}: {' '.join(globs)}")
            continue
        try:
            got = temp_list(route, globs, {e}, 90, {e} if before else set())
            rows += [x for x in got if x[1] != "kept"]
            if before and {x[1] for x in got if x[1] in ("folder", "unread") and re.match(rf"{e}(_|$)", Path(x[0]).name)} == {"folder"}:
                listed(spec, {e}, "passed")
        except (OSError, subprocess.TimeoutExpired) as x:
            out.append(f"  {goes_}: {' '.join(globs)} ({type(x).__name__})")
    rows = sorted({p: k for p, s, k, _ in rows if s not in ("folder", "unread")}.items(), key=lambda x: -x[1])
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


def goes(route: str, globs: list, ids: set, old: set, live: list, wanted, whole: dict | None = None) -> tuple:
    """([(path, its investigation's folder, KB)] that may go, {why: KB} of what stays, the investigations that have a folder there, "!E-NNNN" where one could not be read whole) on one storage.
    whole: filled with {E-NNNN: {its folder: KB}} of the folders that a row, or an open investigation's naming them, holds as a whole. Raises as temp_list."""
    import lab
    held = {}                                              # folder -> what of it a live run names ("" = all of it)
    for n in live:
        for m in re.finditer(r"/(E-\d+[^/\s'\"]*)(?:/([^/\s'\"]*))?", n):
            held.setdefault(m.group(1), set()).add(m.group(2) or "")
    told, disk = set(), lambda rt, g: (rt if rt.startswith("ssh") else "", str(Path(g).parent))
    for x, r in keeps():                                   # `only`: of that one folder on that one storage; where two have its name, the row's path is the exact one of a single storage, or its "at" (a word of the route) says which
        up = Path(str(r.get("path"))[:-len(x)]) if str(r.get("path")).endswith(x) else None
        if r.get("only") is not True or not up:
            continue
        near = {disk(rt, g) for rt, gs, _ in places() for g in gs if Path(g).parent.name == up.name and str(r.get("at") or "") in rt}
        near = {k for k in near if k[1] == str(up)} or near
        if len(near) == 1 and near & {disk(route, g) for g in globs}:
            told.add((min(near)[1], x.split("/")[0]))
    go, kept, found, rows = [], {}, set(), {x for x, _ in keeps() if "/" not in x}
    for p, state, k, f in temp_list(route, globs, ids, old=old):
        if state in ("folder", "unread"):
            found.add("!" * (state == "unread") + re.match(r"E-\d+", Path(p).name).group(0))
            continue
        why = "kept" if state == "kept" else ""
        for q in [Path(f), *(x for x in reversed(Path(p).parents) if len(x.parts) > len(Path(f).parts)), Path(p)]:         # this investigation's folder, and any other's on the way down
            if why or not (m := re.match(r"E-\d+", q.name)):
                continue
            e, h, top = m.group(0), held.get(q.name, set()), (Path(p).relative_to(q).parts or ("",))[0]
            why = ("check owed" if (Path("experiments") / e).is_dir() and lab.pending(Path("experiments") / e) else "named by a live run" if "" in h or top in h or h and not top
                   else "named by an open investigation" if wanted(str(q.parent / e), (str(q.parent), q.name) in told) else "")
        why = why or {"recent": "changed in 24 h", "foreign": "of another account"}.get(state, "")
        if why:
            kept[why] = kept.get(why, 0) + k
            if whole is not None and (why == "named by an open investigation" or why == "kept" and Path(f).name in rows):
                x = whole.setdefault(re.match(r"E-\d+", Path(f).name).group(0), {})
                x[f] = x.get(f, 0) + k
        else:
            go.append((p, f, k))
    return go, kept, found


def temp_sweep(route: str, globs: list, live: list, wanted, spec: str, whole: dict | None = None) -> str:
    """Removes what lies in the storage folders of finished investigations (`over`, `goes`). '' when there is none."""
    import shlex
    ids, old = over(spec)
    if not ids:
        return ""
    kb = 0
    try:
        go, kept, _ = goes(route, globs, ids, old, live, wanted, whole)
    except (OSError, subprocess.TimeoutExpired) as x:
        return f"temporary storage {route}: failed to look ({str(x)[:200]}); nothing removed" + (
            " (137 = killed: some clusters end a container whose name does not start with the user's: `docker run --name <user>_...`, top of templates/sites.md)" if "rc 137" in str(x) and "docker run" in route else "")
    if go:
        busy = set()                                       # a container's /proc shows its own processes only: where this machine sees the same folders, it is asked too
        here = [] if route.startswith("ssh") or route == "bash -c" else [Path(g).parent for rt, gs, _ in places() if rt == "bash -c" for g in gs]
        as_here = {f"{u}{x[len(str(Path(f).parent)):]}": x for x, f, _ in go for u in here if u.name == Path(f).parent.name}        # under every name it may have on this machine
        for way, names in ((route, {x: x for x, _, _ in go}), ("bash -c", {a: x for a, x in as_here.items() if os.path.lexists(a)})):
            if names:
                u = subprocess.run([sys.executable, str(HERE / "unused.py"), "--ssh", way, *names], capture_output=True, text=True, timeout=300 + 60 * len(go))
                b = set(re.findall(r"^in use: (.+?) \(", u.stdout, re.M))
                busy |= set(names.values()) if u.returncode and not b or "check failed" in u.stdout else {names[x] for x in b if x in names}
        kept.update({"in use there": sum(k for x, _, k in go if x in busy)} if busy else {})
        go = [x for x in go if x[0] not in busy]
    if go:
        d = subprocess.run(shlex.split(route) + [f"env OLD={shlex.quote(' '.join(sorted(old)))} {tz()} bash -s -- " + " ".join(shlex.quote(x) for p, f, _ in go for x in (p, f))],
                           input=TEMP_REMOVE, capture_output=True, text=True, timeout=3600)
        if d.returncode:
            kept[f"failed to remove (rc {d.returncode})"] = sum(k for _, _, k in go)
        else:
            kb = sum(k for x, _, k in go if f"changed: {x}" not in d.stdout.splitlines())
    return f"temporary storage {route}: {kb / 1048576:.1f} GB of {len(ids)} finished investigations removed; stays " + (", ".join(f"{k / 1048576:.1f} GB {w}" for w, k in sorted(kept.items())) or "none")


def wanted_by() -> object:
    """(folder, told apart) -> does an open investigation of any project name it. Told apart: rows with `"only": true` in this project's keep.jsonl say exactly what of that
    investigation the open ones here still read, so a name in their code no longer holds the rest; one of another project's still does. What is read is not known: everything is named."""
    texts: list = []

    def f(path: str, told: bool = False) -> bool:
        if not texts:
            try:
                texts.append(reads())
            except (OSError, ValueError):
                texts.append(None)
        return texts[0] is None or named(path, [t for t in texts[0] if not (told and t[0])])
    f.texts = texts
    return f


def waiting() -> dict:
    """{place: investigations opened without the storage line, finished, whose files there nobody has looked through}."""
    r, old = passes(), over()[1]
    return {spec: w for _, _, spec in places() if (w := old - {*r["passed"].get(spec, []), *r["absent"].get(spec, [])})}


def live_runs() -> list:
    import lab
    _, old = finished()
    return [str(x.get("cmd", "")) for d in Path("experiments").glob("E-*") if d.name not in old for x in lab.runs(d).values() if lab.run_state(x)[0] == "live"]


def storage(done: str = "") -> int:
    """`hourly.py --storage`: the researcher's one pass over what finished investigations opened without a `- Storage:` line left on the storages (user 12-30: they were kept for his word
    and he was asked for it seven times). It lists the files of LARGE and more that go; `--storage "<what was put aside and why>"` ends the pass for what was listed, place by place, and the
    hourly check removes it."""
    todo = waiting()
    if done:
        r = passes()
        if not r["seen"] and not todo:
            print("nothing is left to look through: no pass is needed")
            return 0
        if not r["seen"]:
            print("nothing was listed yet: `python3 scripts/hourly.py --storage` first")
            return 1
        for spec, ids in r["seen"].items():
            r["passed"][spec] = sorted({*r["passed"].get(spec, []), *ids})
        PASSED.write_text(json.dumps({**r, "seen": {}, "kept": [*r["kept"], f"{time.strftime('%Y-%m-%d %H:%M')} {done}"]}, ensure_ascii=False) + "\n")
        print("noted: the hourly check removes what was listed, from its next sweep on" + "".join(f"\nstill to list: {len(v)} investigation(s) at {k}" for k, v in waiting().items()))
        return 0
    if not todo:
        print("no finished investigation without a `- Storage:` line is left to look through")
        return 0
    live, wanted, bad = live_runs(), wanted_by(), 0
    for route, globs, spec in places():
        if not (old := over()[1] - set(passes()["passed"].get(spec, []))):
            continue
        try:
            go, kept, found = goes(route, globs, old, old, live, wanted)
        except (OSError, subprocess.TimeoutExpired) as x:
            print(f"{route}: NOT LOOKED THROUGH ({str(x)[:200]})")
            bad = 1
            continue
        if not found:
            print(f"{route}: no investigation's folder is there ({' '.join(globs)}): nothing is taken as looked through")
            continue
        shut_ = {x[1:] for x in found if x[0] == "!"}
        if shut_ & old:
            print(f"  not read whole here, so not taken as looked through: {', '.join(sorted(shut_ & old))}")
        listed(spec, (old & found) - shut_)
        listed(spec, old - found - shut_, "absent")
        print(f"\n{route}: {sum(k for _, _, k in go) / 1048576:.1f} GB goes; stays " + (", ".join(f"{k / 1048576:.1f} GB {w}" for w, k in sorted(kept.items())) or "none"))
        print("\n".join(f"  {k / 1048576:.2f} GB  {p}" for p, _, k in sorted(go, key=lambda x: -x[2])))
    print("\nOnly files of 50 MB and more go. Put aside what a claim or a later step needs and cannot be made again cheaply: into the folder's keep/, or a row in process/keep.jsonl "
          '({"path", "for", "until", "added"}). `named by an open investigation`: write the builds its next steps read as such rows with `"only": true`, and the rest of that folder goes too. '
          'Then: `python3 scripts/hourly.py --storage "<what you put aside and why>"`. This is yours to decide; the user is not asked.')
    return bad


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


def reads() -> list:
    """[(this project?, code and commands, notebooks and plans)] of the open investigations of every project of this user. A closed investigation's
    folder is still in use when an open one names it (12-23: E-0121 scored on the files of the closed E-0086; nobody had written a keep row)."""
    here, out = str(Path.cwd().resolve()), []
    for root in roots():
        shut, past = finished(root)
        shut = shut | past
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


def named(path: str, texts: list) -> bool:
    """`<parent>/<name>` anywhere; its name alone in this project's code, or beside the parent's in another's (paths are often put together from
    parts; numbers repeat between projects). What is named under its keep/ does not hold the rest, and its records in the project are not its storage."""
    p = Path(path)
    end = r"(?![A-Za-z0-9]|/keep(?:[/\s'\"`),;]|$)|/runs/)"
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
    if any(re.match(r"^\s*-\s*Run scratch:", ln) or ASSETS.match(ln) for ln in block):
        subprocess.Popen([sys.executable, str(HERE / "hourly.py"), "--scratch"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    return f.read_text(errors="replace") if f.is_file() else ""


def scratch() -> int:
    """The one owner of investigations' files on the storages (user 12-21: where the runs are too; 12-28 temporary as a whole; 12-30 one rule for all, the older ones by approved file
    names retired: they covered no investigation of two projects and asked the user for the rest). Every place of `places` is looked through and what finished investigations left
    there goes (`temp_sweep`): nothing of it changed in 24 h, no live run, open investigation or keep row names it, and unused.py finds it unused there.
    Fails closed: an unreachable host or an unknown folder stays. One line per place in process/scratch.txt."""
    import fcntl
    sys.path.insert(0, str(HERE))
    import sites
    all_ = places()
    odd = [ln.strip() for ln in sites.mine()[1] or [] if re.match(r"^\s*-\s*Run scratch:", ln) and not re.search(r"\S\s+::\s+\S", ln)]
    if not all_ and not odd:
        return 0
    lock = open("process/scratch.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                       # a sweep still runs
    f = Path("process/scratch.txt")
    before = f.read_text(errors="replace").splitlines() if f.is_file() else []
    report, live, wanted, wait = [f"unreadable line `{ln}` (`- Run scratch: <route> :: <folders>`)" for ln in odd], live_runs(), wanted_by(), waiting()
    try:
        held = json.loads(HELD.read_text())
    except (OSError, ValueError):
        held = {}
    if wait:
        report.append(f"{len(set().union(*wait.values()))} investigations finished before their storage was temporary: `python3 scripts/hourly.py --storage` lists what they hold; it stays until that pass is done")
    for route, globs, spec in all_:
        # a shared disk once a day (12-24: a network disk lists ~100 files a second, the walk took 26 minutes of every hour); each hour while the
        # quota is short, and the next hour after a check that could not be made. The stamp names the whole line: two lines may differ in folders only.
        key = format(zlib.crc32(f"{spec} {passes()['passed'].get(spec)}".encode()), "08x")
        last = next((ln for ln in before if not route.startswith("ssh") and (m := re.search(rf"\[swept (\S+ \S+) {key}\]$", ln))
                     and time.time() - time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M")) < 23.5 * 3600), "")
        if last and not any(left < 2 * need for _, left, need in room()):
            report.append(last)
            continue
        said = temp_sweep(route, globs, live, wanted, spec, whole := {})
        if "failed to look" not in said:
            held[spec] = whole
        if re.search(r"container \S+ is not running|No such container", said):              # a stopped (paused) site: nothing writes there, no failure
            said = f"temporary storage {route}: container stopped, nothing to sweep"
        sure = "failed" not in said and None not in wanted.texts
        report.append((said or f"temporary storage {route}: " + (f"{len(wait[spec])} finished investigations wait for `hourly.py --storage`" if spec in wait else "no finished investigation")) + f" ({' '.join(globs)})" + (time.strftime(f" [swept %Y-%m-%d %H:%M {key}]") if sure else ""))
    Path("process/scratch.tmp").write_text(f"{time.strftime('%Y-%m-%d %H:%M')}\n" + "".join(x + "\n" for x in report))
    os.replace("process/scratch.tmp", "process/scratch.txt")
    Path("process/scratch.tmp").write_text(json.dumps({s: held[s] for _, _, s in all_ if s in held}) + "\n")
    os.replace("process/scratch.tmp", HELD)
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


MAINT_FAIL = re.compile(r"^(maint: (.+?) failed|(PUSH|COMMIT|GIT) FAILED|temporary storage (.+?): failed to look)")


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
    lines += [ln for ln in scratch_start().splitlines() if "unreadable" in ln or "failed" in ln] + held_lines()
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
            lines.insert(0, f"storage: less than {2 * keep_:g} GB of your quota is left on {m} (`quota -s`): free some before big outputs; under {keep_:g} GB no GPU run that may write there starts")
    import lab
    out = part("research review", [py, str(HERE / "review.py"), "tick"], 240) + part("reviews owed", [py, str(HERE / "review.py"), "owed"], 30)
    lines += [ln for ln in out.splitlines() if ln.startswith("REVIEW ")]
    out = part("inbox", [py, str(HERE / "issue.py"), "list"], 60) if not __import__("os").environ.get("KIT_NO_INBOX") else ""
    lines += [f"INBOX {ln}" for ln in out.splitlines() if ln.strip()]
    lines += [ln for ln in part("checks owed", [py, str(HERE / "lab.py"), "pending"], 60).splitlines() if ln.startswith("CHECK ")]
    lines += lab.recent_ends(3) + lab.idle_gpus() + lab.gpu_losses() + (idle := idle_line()) + spare(probe, idle) + lab.told()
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


EDITORS_GB = 9.5      # from here the kit's own share falls under 2 GB; at about 12 every window stands still (01-02, docs/PROCESS_history.md)


def windows(proc: str = "/proc") -> str:
    """'' or one line for the user's status (01-02): on a login node that caps the user, what is open outside the kit's limit passes EDITORS_GB. Only the editors grow
    without end (0.45 GB a day), and only reloading a window gives it back: the largest one by name, and what its sessions do now (Claude Code's own record, ~/.claude/sessions)."""
    try:
        r = subprocess.run(["bash", str(HERE / "login_cap.sh"), "--outside"], capture_output=True, text=True, timeout=10)
        gb = int(r.stdout) / 2**30 if r.returncode == 0 else 0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return ""
    if gb < EDITORS_GB:
        return ""
    kids, hosts, args = {}, {}, {}
    for d in Path(proc).glob("[0-9]*"):
        try:
            if d.stat().st_uid != os.getuid():
                continue
            args[d.name] = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            st = dict(ln.split(":", 1) for ln in (d / "status").read_text().splitlines() if ":" in ln)
            kids.setdefault(st["PPid"].strip(), []).append(d.name)
            if "--type=extensionHost" in args[d.name]:
                hosts[d.name] = int(st["RssAnon"].split()[0]) / 2**20
        except (OSError, KeyError, ValueError):
            continue
    head = f"편집기 메모리 {gb:.1f} GB (12 GB쯤이면 모든 창이 멈춥니다): "
    if not hosts:
        return head + "안 쓰는 창을 닫아 주세요"
    h = max(hosts, key=hosts.get)
    where, says = {}, []
    for k in kids.get(h, []):
        try:
            c = os.readlink(f"{proc}/{k}/cwd")
            if c != str(Path.home()) and not c.startswith(f"{Path.home()}/."):
                where[c] = where.get(c, 0) + 1
        except OSError:
            pass
        if "/claude" not in args.get(k, "").split(" ")[0]:
            continue
        try:
            s = json.loads((Path.home() / f".claude/sessions/{k}.json").read_text())
            state = {"idle": "쉬는 중", "busy": "일하는 중"}.get(s.get("status"), "상태 모름")
        except (OSError, ValueError):
            s, state = {}, "상태 모름"
        n = sum(1 for x in kids.get(k, []) if "shell-snapshots" in args.get(x, ""))
        says.append(f"{s.get('name') or '이름 없음'} {state}" + (f", 명령 {n}개 실행 중" if n else ""))
    name = "/".join(Path(max(where, key=where.get)).parts[-2:]) if where else f"pid {h}"
    return (head + f"가장 큰 Cursor 창 {name} ({hosts[h]:.1f} GB)을 쉬는 때에 새로 고쳐 주세요 (Ctrl+Shift+P, Reload Window; 그 뒤 세션마다 '계속')"
            + (f". 지금 그 창의 세션: {' / '.join(says)}" if says else ""))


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
           "process/owner.json", "process/scratch.lock", "process/scratch.txt", "process/scratch.tmp", str(HELD), "process/maint_stamp", "process/check_news.txt", "process/status.txt", "process/gpus.json",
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
    import lab
    for d in Path("experiments").glob("E-*"):                    # what was under way before `lab.py decide` starts from what its plan has first now, not at its next run
        if (d / "log.md").is_file() and lab.underway(d) and d.name not in lab.closed_exps():
            lab.decide_gate(d)
    for d in Path("experiments").glob("E-*"):                    # the course is asked for by the clock and the user's words, not by the researcher thinking of it (01-02)
        if (d / "log.md").is_file() and d.name not in lab.closed_exps() and (why := lab.course_due(d)):
            lab.ask_all(d.name, why)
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
            if m and ln not in act and cut < time.mktime(time.strptime(f"{time.strftime('%Y')}-{m.group(1)}", "%Y-%m-%d %H:%M")) < cut + 4 * 3600:       # ahead of now: last year's
                act.append(ln)
        order = ("REVIEW", "TOLD", "CHECK ", "KIT RULES", "KIT TO DO", "GPU IDLE", "GPU LOSS", "ENDED", "IDLE", "MAINT")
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
    tmp.write_text((q + "\n" if q else "") + f"[{time.strftime('%H:%M')} 매시 점검] {b}\n{gpu or 'GPU: 측정 없음'}\n할 일: {', '.join(todo) or '없음'} (process/check_news.txt)\n" + (w + "\n" if (w := windows()) else "")
                   + "".join(f"질문 ({r['t'][5:]}부터{f', 갈래 ' + r['track'] if r.get('track') else ''}): {r['q']}{lab.beside(r, chr(10) + '  추천: ', chr(10) + '  그동안: ')}\n" for r in wait))
    tmp.replace("process/status.txt")
    print("\n".join(act + out))
    return 0


def main() -> int:
    if not Path("CHARTER.md").exists():
        print("hourly.py: run it from the project root (no CHARTER.md here)")
        return 1
    if "--scratch" in sys.argv[1:]:
        sys.exit(scratch())
    if "--storage" in sys.argv[1:]:
        sys.path.insert(0, str(HERE))
        return storage(" ".join(sys.argv[sys.argv.index("--storage") + 1:]).strip())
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
