#!/bin/bash
# SessionStart hook (startup, resume, compact, clear): print what a fresh or compacted PI session needs; Claude Code
# adds this output to the session's context. Install in the settings of the folder the session is opened at:
#   {"hooks": {"SessionStart": [{"hooks": [{"type": "command",
#      "command": "bash /path/to/project/hooks/session-start.sh /path/to/project [--with-rules]"}]}]}}
# --with-rules: also print the project's CLAUDE.md (use it when the session is opened at a parent folder, whose
# CLAUDE.md files below are loaded only when touched).
# The whole output stays under LIMIT characters: Claude Code moves a longer hook output to a file and shows the
# model only a 2 KB preview (measured 12-07: 5 of 6 compactions lost the Resume part that way). The live state comes
# first; the rules come last and are replaced by a pointer when they do not fit.
# Executors and scouts are started with `--setting-sources user` and never see this.
SITEPY="$(cd "$(dirname "${BASH_SOURCE[0]}")/../scripts" 2>/dev/null && pwd)/sites.py"   # the kit's copy next to this hook
root="${1:-.}"; cd "$root" || exit 0
RULES=0; [ "$2" = "--with-rules" ] && RULES=1
SITEPY="$SITEPY" ROOT="$root" RULES=$RULES LIMIT="${KIT_HOOK_LIMIT:-9000}" python3 - <<'PY' 2>/dev/null || echo "# Resume: hook failed; read RESEARCH.md Now, process/directives.md, decisions.jsonl"
import datetime as dt, glob, json, os
LIMIT = int(os.environ["LIMIT"]); root = os.environ["ROOT"]

def read(p):
    try:
        return open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        return None

def cap(text, n, where):
    return text if len(text) <= n else text[:n].rsplit("\n", 1)[0] + f"\n... (cut: read {where})"

def jsonl(p):
    out = []
    for ln in (read(p) or "").splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out

out = [f"# Resume ({dt.datetime.now():%Y-%m-%d %H:%M}) — files win over any summary; act from these, do not re-read code or logs",
       "HOURLY JOB: CronList now; if the kit's hourly check job is missing, CronCreate it with the verbatim text in "
       "the template's templates/CLAUDE.md \"Hourly check and kit update\" (17 * * * *, recurring), replacing any other.",
       "REPLIES: plain Korean, answer first, ids and terms in words (CLAUDE.md); files in English."]
import subprocess
try:                                    # this machine's block of process/sites.md, or a NEW SITE note (scripts/sites.py)
    site = subprocess.run(["python3", os.environ["SITEPY"] if os.path.exists(os.environ.get("SITEPY", "")) else "scripts/sites.py"], capture_output=True, text=True, timeout=20).stdout.strip()
except (OSError, subprocess.TimeoutExpired):
    site = ""
if site:
    out += ["", "## Site", cap(site, 900, "process/sites.md")]
r = read("RESEARCH.md")
if r is None:
    out += ["", "(no RESEARCH.md: write it from templates/RESEARCH.md)"]
else:
    now, f = [], False
    for ln in r.splitlines():
        if ln.startswith("## "):
            f = ln.startswith("## Now")
            continue
        if f:
            now.append(ln)
    out += ["", "## RESEARCH.md — Now", cap("\n".join(now).strip(), 3500, "RESEARCH.md")]

ch = read("CHARTER.md")                 # the goal and the research directions the user added drive the work
if ch is not None:
    sec, cur = {}, None
    for ln in ch.splitlines():
        if ln.startswith("## "):
            cur = ln[3:].strip().lower()
            sec[cur] = []
        elif cur is not None and ln.strip() and not ln.lstrip().startswith(("<!--", "-->")):
            sec[cur].append(ln)
    goal = next((v for k, v in sec.items() if "goal" in k), [])
    dirs = next((v for k, v in sec.items() if "directions the user added" in k), [])
    out += ["", "## CHARTER.md — goal (section 1: main goal, areas, how work is chosen, rules)",
            cap("\n".join(goal).strip(), 1800, "CHARTER.md")]
    if dirs:
        out += ["", "## CHARTER.md — directions the user added (act on them: PROCESS.md, Theses)",
                cap("\n".join(dirs).strip(), 1200, "CHARTER.md")]

d = read("process/directives.md")
if d is not None:
    act = d.split("## Retired")[0].splitlines()
    ents = []                                                         # whole entries: first line + continuations
    for ln in act:
        if ln.startswith("- "):
            ents.append([ln])
        elif ents and ln.strip() and ln[:1] in " \t" and "PI reading" not in ln:
            ents[-1].append(ln)
    items = ["\n".join(e) for e in ents]
    keep, n = [], 0
    for e in reversed(items):                                         # newest last in the file: keep the newest
        if n + len(e) > 2000:
            break
        keep.insert(0, e); n += len(e) + 1
    size = len("\n".join(act).encode())
    if len(keep) < len(items) or size > 3072:                         # say so first, before the list
        out += ["", f"DIRECTIVES INCOMPLETE: {len(items)} active, {size // 1024} KB (cap 3 KB), {len(items) - len(keep)} not shown"
                " -> read process/directives.md in full before deciding, dispatching or launching, and consolidate it now"
                " (PROCESS.md, the process/directives.md row)"]
    out += ["", "## Active directives (whole entries; the PI's own readings are in the file)"] + keep

m = read("process/memory.md")          # the project's portable memory (lessons, preferences, pointers): travels with git
if m is not None:
    items = [ln for ln in m.splitlines() if ln.startswith("- ")]
    keep, n = [], 0
    for ln in reversed(items):                                        # newest last in the file: keep the newest whole
        if n + len(ln) > 1800:
            break
        keep.insert(0, ln); n += len(ln) + 1
    out += ["", "## Project memory (process/memory.md)"] + keep
    if len(keep) < len(items):
        out.append(f"... {len(items) - len(keep)} older items: read process/memory.md")

closed = {o.get("exp") for o in jsonl("knowledge/outcomes.jsonl")}
run, stale = [], {}
for f in sorted(glob.glob("experiments/*/jobs.jsonl")):
    exp = f.split("/")[1]
    last = {}
    for x in jsonl(f):
        if x.get("run_id"):
            last[x["run_id"]] = {**last.get(x["run_id"], {}), **x}
    for rid, x in last.items():
        if x.get("status") in (None, "running", "launched", "unknown"):
            if exp in closed:
                stale.setdefault(exp, []).append(rid)
            else:
                run.append(f"- {exp} {rid} {x.get('where', '')} {x.get('status') or ''}".rstrip())
out += ["", "## Jobs not reconciled yet (experiments/*/jobs.jsonl)"] + (run[-15:] or ["- none"])
if len(run) > 15:
    out.append(f"... {len(run) - 15} more: read experiments/*/jobs.jsonl")
for exp, ids in stale.items():
    out.append(f"- {exp} {', '.join(ids[:4])}{' ...' if len(ids) > 4 else ''} <- E is CLOSED: fix these {len(ids)} lines")

byid = {}
for x in jsonl("decisions.jsonl"):
    k = x.get("id", len(byid))
    byid[k] = {**byid.get(k, {}), **x}
dec = [f"- {k} {x.get('what', '')}"[:200] for k, x in byid.items() if x.get("status", "open") == "open"]
out += ["", "## Open decisions (decisions.jsonl)"] + (dec[-10:] or ["- none"])
if len(dec) > 10:
    out.append(f"... {len(dec) - 10} more: read decisions.jsonl")
out += ["", "Helpers: `source scripts/kit.sh` (cl, cx, ex, cresult). Wait: `python3 scripts/watch.py --until <next check, <= 30 min>` (PROCESS.md, The loop)."]

text = cap("\n".join(out), LIMIT - 200, "RESEARCH.md / process/directives.md")
if os.environ["RULES"] == "1":
    rules = read("CLAUDE.md") or ""
    head = f"# Project rules ({root}/CLAUDE.md)\n"
    if len(text) + len(head) + len(rules) + 2 <= LIMIT:
        text += "\n\n" + head + rules
    else:
        text += f"\n\n# Project rules: read {root}/CLAUDE.md now (too long to print here)"
print(text)
PY
exit 0
