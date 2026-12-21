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
# Machine settings from the template clone, every start (12-17: aqrl_main, qtopics_rl and subset819sb ran with no
# launch guard, no effort cap and no wake: their sessions load this project hook, so the user-level kit hook that
# installs them never ran there). install_hook.py --machine is idempotent and runs detached after the Resume.
# kit.json "machine": false skips it (a project whose directives forbid touching ~/.claude or ~/.ssh; issue
# 261217-2025-actquant-ec2b): that machine then needs `install_hook.py` run once by hand.
machine_on() { python3 -c 'import json
try:
    d = json.load(open("kit.json"))
except (OSError, ValueError):
    d = {}
raise SystemExit(1 if isinstance(d, dict) and d.get("machine", True) is False else 0)'; }
if [ -z "$KIT_NO_MAINT" ] && machine_on; then
  ( clone=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import sites; print(sites.get("template clone") or sites.template_found())' \
      "$(dirname "$SITEPY")" 2>/dev/null)
    [ -f "$clone/scripts/install_hook.py" ] && [ ! -f "$clone/CHARTER.md" ] &&
      python3 "$clone/scripts/install_hook.py" --machine "$(pwd)" --cwd "${CLAUDE_PROJECT_DIR:-$(pwd)}" --quiet
  ) </dev/null >/dev/null 2>&1 &
fi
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

tidy = []
out = [f"# Resume ({dt.datetime.now():%Y-%m-%d %H:%M}) — files win over any summary; act from these, do not re-read code or logs",
       "CHECK JOB: CronList now; CronDelete every kit check job (17 */3 * * *, 'Regular PI check (kit, every 3 hours)', or an hourly one), create none "
       "(user 12-20: no fixed check; the armed watch's hourly script check wakes you when something needs an act).",
       "REPLIES: plain Korean, answer first, ids and terms in words; quiet wake: no text; result: at most 5 lines; summary: only when the user asks for the state (CLAUDE.md); files in English."]
import re, subprocess, time
try:
    _k = json.load(open("kit.json"))
    LAB = isinstance(_k, dict) and _k.get("mode") == "lab"
except (OSError, ValueError):
    LAB = False
if LAB:                                 # lab: no PI check job, no PI queue (the PI process's lines stay out of its Resume)
    out = [x for x in out if not x.startswith("CHECK JOB")]
if LAB:
    out[1] = ("LAB MODE: you are the researcher (CLAUDE.md); PROCESS.md, plans and gates do not apply. A research review comes every 6 h (process/review/: "
              "answer every finding in one decisions.jsonl row). CronList: CronDelete any kit check job.")

def section(text, name):
    body, f = [], False
    for ln in text.splitlines():
        if ln.startswith("## "):
            f = ln[3:].strip().lower().startswith(name)
            continue
        if f:
            body.append(ln)
    return "\n".join(ln for ln in body if not ln.lstrip().startswith(("<!--", "-->"))).strip()

# Order = what a compacted PI must not lose (12-17 review: Queue was never printed, directives and Now were cut,
# rejections and stale requests came after long narrative): Now, directives (rejections first), Queue, jobs,
# decisions, then goal, site and memory. The total is capped at the end, so the last parts give way first.
r = read("RESEARCH.md")
if r is None:
    out += ["", "(no RESEARCH.md: write it from templates/RESEARCH.md)"]
else:
    now = section(r, "now")
    need = ["Goal status", "Investigations", "Running", "Next", "Results"] if LAB else ["Goal status", "Plan", "Method in use", "Reply owed", "Running", "Next", "Ruled out"]
    miss = [k for k in need if not re.search(r"^\s*-\s*" + re.escape(k) + r"\b", now, re.M | re.I)]
    if miss:
        out += ["", f"NOW INCOMPLETE: no {', '.join(miss)} line in RESEARCH.md Now ({'CLAUDE.md, Records' if LAB else 'templates/RESEARCH.md'}): write them first"]
    out += ["", "## RESEARCH.md — Now", cap(now, 2600, "RESEARCH.md")]
    if LAB:                             # lab mode (kit.json): the researcher's open investigations, from their notebooks
        try:
            st = subprocess.run(["python3", os.path.join(os.path.dirname(os.environ.get("SITEPY", "scripts/sites.py")), "lab.py"), "status", "--resume"],
                                capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            st = "lab.py status failed: run it"
        out += ["", "## Investigations (lab mode: scripts/lab.py status)", cap(st, 2600, "python3 scripts/lab.py status --resume")]
    cn = "process/check_news.txt"       # the hourly check run from cron (scripts/wake.py, hourly.py --maint): what it did and what needs an act
    if not LAB and os.path.isfile(cn) and time.time() - os.path.getmtime(cn) < 12 * 3600:   # lab: the status hook gives it (one path)
        out += ["", "## Hourly check (process/check_news.txt)", cap(open(cn, errors="replace").read().strip(), 1200, cn)]
    if len(now) > 2600:   # TIDY lines: a part the Resume cannot show whole (the only size limit, user 12-18)
        tidy.append(f"TIDY: RESEARCH.md Now is {len(now)} chars, the Resume shows 2600: rewrite it in place (merge, drop what is done)")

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
    rej = [e for e in items if re.search(r"\brejected:", e, re.I)]
    rest = [e for e in items if e not in rej]
    keep, n = [], 0
    for e in rej + rest[::-1]:                                        # rejections always, then the newest first
        if n + len(e) > 2300 and e not in rej:
            continue
        keep.append(e); n += len(e) + 1
    keep = [e for e in items if e in keep]                            # file order
    gone = [re.match(r"-\s*(\S+)", e).group(1) for e in items if e not in keep and re.match(r"-\s*(\S+)", e)]
    out += ["", "## Active directives (whole entries, rejections always; the PI's readings are in the file)"] + keep
    if gone:
        out.append(f"DIRECTIVES INCOMPLETE: {len(gone)} of {len(items)} active not shown ({', '.join(gone)[:300]}): "
                   "grep those ids in process/directives.md before deciding")
        tidy.append(f"TIDY: directives Active does not fit the Resume ({len(gone)} entries not shown): dtidy")

if r is not None and not LAB:          # lab: the investigations above are the queue, the run records their status (one reader)
    q = section(r, "queue")
    if q:
        out += ["", "## RESEARCH.md — Queue (an item with no progress for 6 h gets its next step first)", cap(q, 1300, "RESEARCH.md")]
        if len(q) > 1300:
            tidy.append(f"TIDY: RESEARCH.md Queue is {len(q)} chars, the Resume shows 1300: reconcile it with finished work")

if not LAB:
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
    out += ["", "## Jobs not reconciled yet (experiments/*/jobs.jsonl)"] + (run[-12:] or ["- none"])
    if len(run) > 12:
        out.append(f"... {len(run) - 12} more: read experiments/*/jobs.jsonl")
    if stale:                               # one line: a long list here pushed decisions and the goal out of the Resume
        lst = ", ".join(f"{e} ({len(i)})" for e, i in stale.items())
        out.append(f"- CLOSED experiments with open run lines: {lst[:300]}{' ...' if len(lst) > 300 else ''} -> "
                   "`python3 scripts/watch.py --reconcile`")

byid = {}
for x in jsonl("decisions.jsonl"):
    k = x.get("id", len(byid))
    byid[k] = {**byid.get(k, {}), **x}
dec = [f"- {k} {x.get('what', '')}"[:200] for k, x in byid.items() if x.get("status", "open") == "open"]
out += [] if LAB else ["", "## Open decisions (decisions.jsonl)"] + (dec[-10:] or ["- none"])
if len(dec) > 10 and not LAB:
    out.append(f"... {len(dec) - 10} more: read decisions.jsonl")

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
            cap("\n".join(goal).strip(), 1500, "CHARTER.md")]
    if dirs:
        out += ["", "## CHARTER.md — directions the user added (act on them: PROCESS.md, Theses)",
                cap("\n".join(dirs).strip(), 1000, "CHARTER.md")]

try:                                    # this machine's block of process/sites.md, or a NEW SITE note (scripts/sites.py)
    site = subprocess.run(["python3", os.environ["SITEPY"] if os.path.exists(os.environ.get("SITEPY", "")) else "scripts/sites.py"], capture_output=True, text=True, timeout=20).stdout.strip()
except (OSError, subprocess.TimeoutExpired):
    site = ""
if site:
    out += ["", "## Site", cap(site, 800, "process/sites.md")]

m = read("process/memory.md")          # the project's portable memory (lessons, preferences, pointers): travels with git
if m is not None:
    items = [ln for ln in m.split("## Archive")[0].splitlines() if ln.startswith("- ")]   # Archive: merged originals
    keep, n = [], 0
    for ln in reversed(items):                                        # newest last in the file: keep the newest whole
        if n + len(ln) > 1500 and keep:                               # the newest is always shown (Codex 12-18)
            break
        keep.insert(0, ln); n += len(ln) + 1
    out += ["", "## Project memory (process/memory.md)"] + keep
    if len(keep) < len(items):
        out.append(f"... {len(items) - len(keep)} older items not shown: read process/memory.md")
        tidy.append(f"TIDY: memory has {len(items) - len(keep)} items the Resume cannot show: mtidy")
out += ["", "Lab: `python3 scripts/lab.py` (new, log, run, result, check, close, choose, status). No wait: ends, reviews, checks owed and "
        "IDLE come by themselves to the session opened last (process/owner.json)." if LAB else
        "Helpers: `source scripts/kit.sh` (cl, cx, ex, cresult). Wait: `python3 scripts/watch.py` (<= 29 min) (PROCESS.md, The loop)."]

text = cap("\n".join(out[:3] + tidy + out[3:]), LIMIT - 200, "RESEARCH.md / process/directives.md")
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
