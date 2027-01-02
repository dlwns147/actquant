#!/bin/bash
# SessionStart hook (startup, resume, compact, clear): print what a fresh or compacted researcher session needs; Claude Code
# adds this output to the session's context. Install in the settings of the folder the session is opened at:
#   {"hooks": {"SessionStart": [{"hooks": [{"type": "command",
#      "command": "bash /path/to/project/hooks/session-start.sh /path/to/project [--with-rules] [--part K | --all]"}]}]}}
# --with-rules: also print the project's CLAUDE.md (use it when the session is opened at a parent folder, whose
# CLAUDE.md files below are loaded only when touched).
# No record is shortened. Claude Code shows about 10,000 characters of ONE hook command (a longer output goes to a file, with a 2 KB
# preview), but every command whole (measured 12-24: six of 8,900 each), so the text is dealt out over PARTS commands of LIMIT
# characters: this one prints part 1, the user-level kit-hook.sh --part 2..PARTS the rest (install_hook.py). `--all`: everything, by hand.
# Read-only model calls are started with `--setting-sources user` and never see this.
SITEPY="$(cd "$(dirname "${BASH_SOURCE[0]}")/../scripts" 2>/dev/null && pwd)/sites.py"   # the kit's copy next to this hook
root="${1:-.}"; cd "$root" || exit 0
RULES=0; PART=1; shift
while [ $# -gt 0 ]; do case "$1" in --with-rules) RULES=1;; --all) PART=0;; --part) PART="$2"; shift;; esac; shift; done
# which start this is (the hook's stdin; kit-hook.sh, which has read it, passes it on)
[ -n "$KIT_HOOK_IN" ] || [ -t 0 ] || KIT_HOOK_IN=$(timeout 2 cat); export KIT_HOOK_IN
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
if [ "$PART" = 1 ] && [ -z "$KIT_NO_MAINT" ] && machine_on; then
  ( clone=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import sites; print(sites.get("template clone") or sites.template_found())' \
      "$(dirname "$SITEPY")" 2>/dev/null)
    [ -f "$clone/scripts/install_hook.py" ] && [ ! -f "$clone/CHARTER.md" ] &&
      python3 "$clone/scripts/install_hook.py" --machine "$(pwd)" --cwd "${CLAUDE_PROJECT_DIR:-$(pwd)}" --quiet
  ) </dev/null >/dev/null 2>&1 &
fi
SITEPY="$SITEPY" ROOT="$root" RULES=$RULES PART="$PART" LIMIT="${KIT_HOOK_LIMIT:-9000}" PARTS=20 python3 - <<'PY' 2>/dev/null || echo "# Resume: hook failed; read RESEARCH.md Now, process/directives.md, decisions.jsonl"
import datetime as dt, hashlib, json, os, re, subprocess, sys, time
LIMIT, PART, PARTS = (int(os.environ[k]) for k in ("LIMIT", "PART", "PARTS"))
root = os.path.abspath(".")

def read(p):
    try:
        return open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        return None

def bare(text):                         # without the templates' <!-- notes -->
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)

def section(text, name):
    body, f = [], False
    for ln in bare(text).splitlines():
        if ln.startswith("## "):
            f = ln[3:].strip().lower().startswith(name)
            continue
        if f:
            body.append(ln)
    return "\n".join(body).strip()

def standing(text):
    """The comparison table without the rows under `### Superseded` (measurements another one replaced): every other row whole, and how many there are and where (01-01: 75 rows, old ones beside
    the present ones, were read anew at each of 21 compactions a day)."""
    out, off, n = [], False, 0
    for ln in text.splitlines():
        if ln.startswith("### "):
            off = ln[4:].strip().lower().startswith("superseded")
        if not off:
            out.append(ln)
        elif ln.startswith("|") and not re.fullmatch(r"[\s|:-]+", ln) and not re.match(r"\|\s*what\s*\|", ln, re.I):
            n += 1
    return "\n".join(out).strip() + (f"\n\n{n} replaced measurements are only in RESEARCH.md, `### Superseded`: look there before you measure or propose an older form again" if n else "")

def tool(name, *a):
    try:
        c = subprocess.run(["python3", os.path.join(os.path.dirname(os.environ["SITEPY"]), name), *a], capture_output=True, text=True, timeout=10)
        return c.stdout.strip() or (f"{name} failed: run python3 scripts/{name} {' '.join(a)}" if c.returncode else "")
    except (OSError, subprocess.TimeoutExpired):
        return f"{name} failed: run python3 scripts/{name} {' '.join(a)}"

def build():
    """[(title, where it lives, whole text)] in the order a compacted session needs them."""
    out, state, table = [], [], []         # the user's rules, words and goal; then where the work stands; what the work is compared against comes last, being the longest
    r = read("RESEARCH.md")
    if r is None:
        state.append(("RESEARCH.md", "RESEARCH.md", "(no RESEARCH.md: write it from templates/RESEARCH.md)"))
    else:
        table = [("RESEARCH.md — Compare against", "RESEARCH.md", standing(section(r, "compare against")) or "(no such section in RESEARCH.md yet: whoever keeps that file writes it, CLAUDE.md, Records)")]
        now = section(r, "now")
        need = ["Goal status", "Investigations", "Running", "Results"]
        miss = [k for k in need if not re.search(r"^\s*-\s*" + re.escape(k) + r"\b", now, re.M | re.I)]
        if miss:
            now = f"NOW INCOMPLETE: no {', '.join(miss)} line in RESEARCH.md Now (CLAUDE.md, Records): write them first\n\n" + now
        state.append(("RESEARCH.md — Now", "RESEARCH.md", now))
        q = section(r, "queue")            # what the user asked for or is owed
        if q:
            state.append(("RESEARCH.md — Queue", "RESEARCH.md", q))
        a = ["status", "--resume"] + ([f"--of={OF}"] if OF else [])
        state.append(("Investigations (scripts/lab.py status)", f"python3 scripts/lab.py {' '.join(a)}", tool("lab.py", *a)))
    d = read("process/directives.md")
    if d is not None:
        ents = []                                                     # whole entries: first line + continuations
        for ln in d.split("\n## Retired")[0].splitlines():
            if ln.startswith("- "):
                ents.append(ln)
            elif ents and ln.strip() and ln[:1] in " \t" and "PI reading" not in ln:
                ents[-1] += "\n" + ln
        out.append(("Active directives", "process/directives.md", "\n".join(ents)))
    said = re.split(r"(?m)^(?=- )", bare(read("process/goal_sources.md") or ""))[1:]
    days = [f"{dt.date.today() - dt.timedelta(days=k)}" for k in (0, 1)]
    if new := [x.rstrip() for x in said if any(k in x[:60] for k in days)]:
        out.append((f"What the user said since {days[1]} ({len(said) - len(new)} earlier entries only there)", "process/goal_sources.md", "\n".join(new)))
    ch = read("CHARTER.md")             # the goal and the research directions the user added drive the work
    if ch is not None:
        sec, cur = {}, None
        for ln in bare(ch).splitlines():
            if ln.startswith("## "):
                cur = ln[3:].strip().lower()
                sec[cur] = []
            elif cur is not None and ln.strip():
                sec[cur].append(ln)
        goal = [k for k in sec if "goal" in k][:1]
        for k in goal + [k for k in sec if "directions the user added" in k and k not in goal]:
            out.append((f"CHARTER.md — {k}" + (" (act on them)" if k not in goal else ""), "CHARTER.md", "\n".join(sec[k])))
    out += state
    out.append(("Site", "process/sites.md", tool("sites.py")))         # this machine's block, or a NEW SITE note
    m = read("process/memory.md")       # the project's portable memory: travels with git
    if m is not None:
        out.append(("Project memory", "process/memory.md", "\n".join(ln for ln in re.split(r"(?m)^## Archive", bare(m))[0].splitlines() if ln.strip() and not ln.startswith("# "))))
    if os.environ["RULES"] == "1":
        out.append((f"Project rules ({root}/CLAUDE.md)", f"{root}/CLAUDE.md", read("CLAUDE.md") or ""))
    out += table
    return [(a, b, c.strip()) for a, b, c in out if c.strip()]

OF = ""                                 # whose investigations are shown in full when the project has tracks: this session's tracks, or "lead"

def role():
    """What this session is, when the project has another one (CLAUDE.md, "Two sessions at once")."""
    global OF
    try:
        import importlib.util as u
        sp = u.spec_from_file_location("status_hook", os.path.join(os.path.dirname(os.environ["SITEPY"]), "..", "hooks", "status-hook.py"))
        h = u.module_from_spec(sp)
        sp.loader.exec_module(h)
        if "def track(" not in (read("scripts/lab.py") or ""):          # the project's kit is older than this hook until its next hourly sync
            return []
        pid, ts = h.session_pid(), h.tracks(".")
        try:
            sid = h.clean(json.loads(os.environ.get("KIT_HOOK_IN") or "{}").get("session_id"))
        except (ValueError, AttributeError):
            sid = ""
        me, lead = h.claim(".", pid, sid), h.lease("process/owner.json")
        say = lambda n: f"{n} ({', '.join(ts[n]['exps']) or 'no investigation yet'})"
        if me:
            OF = ",".join(sorted(me))
            HEAD[1] = "You are a researcher of this project (CLAUDE.md). RESEARCH.md Now (an incomplete one too), the charter and the twice-daily reviews are the lead's, not yours."
            if h.stand(".") in me:
                HEAD[1] = ("You are a researcher of this project (CLAUDE.md). Its lead has no session now: until one is open, the twice-daily reviews (`python3 scripts/lab.py choose <id> ...`), the checks "
                           "and kit steps that come to you are yours to answer, RESEARCH.md too; the lead's own research waits.")
            return [f"THIS SESSION HAS TRACK {'; '.join(say(n) for n in sorted(me))}, not the whole project: \"Two sessions at once\" in CLAUDE.md says what is yours and what is the lead's. "
                    "First compare your investigations' runs, partner/ and prior/ answers with their notebooks: what is newer than the last line about it is still to be read."]
        out = []
        if pid and lead and h.lives(lead) and not h.is_pid(lead, pid):
            out.append("ANOTHER OPEN SESSION IS THE PROJECT'S LEAD and gets its news: start nothing here on your own. What the user asks here you do; a direction of work they give "
                       "to this session: `python3 scripts/lab.py track take <name> \"<the user's words>\" [E-NNNN ...]` first (CLAUDE.md, \"Two sessions at once\"). "
                       "Only when the user says this window leads the project: `python3 scripts/lab.py track take lead`.")
        if ts:
            OF = "lead"
            out.append("Tracks, each worked on by a session of its own (not by the lead): " + "; ".join(
                say(n) + ("" if h.lives(h.lease(h.track_file(".", n))) else " NO SESSION NOW: tell the user") for n in ts))
        return out
    except Exception:
        return []

HEAD = [f"# Resume ({dt.datetime.now():%Y-%m-%d %H:%M}) — files win over any summary; act from these",
        "You are the researcher (CLAUDE.md). A research review comes twice a day (noon, midnight; process/review/<id>/findings.md: read each analysis whole, "
        "then `python3 scripts/lab.py choose <id> ...`). CronList: CronDelete any kit check job (the hourly check runs from cron by itself).",
        "REPLIES: plain Korean, answer first, ids and terms in words; quiet wake: no text; result: at most 5 lines; summary: only when the user asks for the state (CLAUDE.md); files in English.",
        "Lab: `python3 scripts/lab.py` (new, prior, log, run, result, ideas, close, choose, status). No wait: ends, reviews and IDLE come by themselves to "
        "the session that has the work: the lead's (process/owner.json) or a track's."]
HEAD += role()

def deal(secs):
    """The sections over at most PARTS texts of LIMIT characters, cut only between lines (a longer line goes on in the next part)."""
    room, parts, cur, left = LIMIT - 500, [], "\n".join(HEAD) + "\n", []
    cur, extra = cur, 700                                             # part 1 also says what the parts hold
    for title, src, text in secs:
        lines, here = [f"\n## {title}"], True
        for ln in text.splitlines():
            lines += [ln[k:k + room - 200] + (" [the line goes on in the next part]" if k + room - 200 < len(ln) else "") for k in range(0, max(1, len(ln)), room - 200)]
        for n, ln in enumerate(lines):
            need = len(ln) + 1 + (len(lines[1]) + 1 if n == 0 and len(lines) > 1 else 0)      # a heading never stands alone
            if len(cur) + need + (extra if not parts else 900 if len(parts) == PARTS - 1 else 0) > room:      # the last part: room for the names
                if len(parts) == PARTS - 1:                           # nothing is left out without its name
                    left.append(f"{title}{'' if n == 0 else ' from: ' + repr(ln[:60])} ({src})")
                    break
                parts.append(cur)
                cur = "" if n == 0 else f"## {title} (goes on)\n"
            cur += ln + "\n"
    parts.append(cur)
    n = len(parts)
    if left:
        parts[-1] += "\nNOT SHOWN, read now: " + "; ".join(left) + "\n"
    say = "" if n == 1 else (f"\nThis Resume has {n} parts, each its own block here, {'NOT every record whole (end of the last part)' if left else 'every record whole'}. A part 2-{n} not among "
                            f"them, read now: `bash {root}/hooks/session-start.sh {root}{' --with-rules' if os.environ['RULES'] == '1' else ''} --part <k>`.\n")
    return [(p if k == 0 else f"# Resume, part {k + 1} of {n}\n{p}").rstrip() + "\n" + (say if k == 0 else "") for k, p in enumerate(parts)]

if PART == 0:
    print("\n".join(HEAD + [f"\n## {a}\n{c}" for a, b, c in build()]))
    sys.exit()
got = deal(build())
if PART == 1:
    try:                                # kept for the commands that print the other parts of this start (kit-hook.sh --part K): one picture, one maker
        start = json.loads(os.environ.get("KIT_HOOK_IN") or "{}")
        if start.get("session_id"):
            d = os.path.join(os.environ.get("KIT_WAKE_DIR") or os.path.expanduser("~/.cache/rloop/wake"), "resume")
            os.makedirs(d, exist_ok=True)
            for f in os.scandir(d):
                if f.stat().st_mtime < time.time() - 3600:
                    os.remove(f.path)
            f = os.path.join(d, hashlib.sha256(f"{start['session_id']} {start.get('source')}".encode()).hexdigest()[:20])
            with open(f"{f}.{os.getpid()}", "w") as o:
                json.dump(got, o)
            os.replace(f"{f}.{os.getpid()}", f)
    except (OSError, ValueError, AttributeError):
        pass
if PART <= len(got):
    print(got[PART - 1], end="")
PY
exit 0
