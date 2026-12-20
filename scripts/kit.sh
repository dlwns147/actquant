# Shell helpers for the PI (no decisions). Use: `source scripts/kit.sh` from the project root in the Bash call that
# needs them (shell functions do not survive between Bash calls, and a compacted session forgets them).
# CLAUDE: the claude binary of THIS site: process/sites.md's block for this machine (scripts/sites.py; a missing or
# "auto" path falls back to the one found here), else CLAUDE.md's "Claude binary:" field, unless already set.
_KD="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
CLAUDE="${CLAUDE:-$(python3 "$_KD/sites.py" get Claude binary 2>/dev/null)}"
CLAUDE="${CLAUDE:-$(grep -m1 'Claude binary:' CLAUDE.md 2>/dev/null | sed -E 's/.*Claude binary: *//; s/[ `]//g')}"
GEMINI="${GEMINI:-$(command -v agy 2>/dev/null || ([ -x "$HOME/.gemini/bin/agy" ] && echo "$HOME/.gemini/bin/agy") || command -v gemini 2>/dev/null || true)}"
HOST_TAG="@$(hostname -s 2>/dev/null || hostname)"   # pids are per machine: lines carry pid@host (watch.py checks only ours)
# process/kit_site.sh (optional, the project's own, never copied from the kit): site-only shell lines (e.g. a PATH
# entry for a Codex wrapper), so kit.sh can be copied whole on upgrades.
[ -f "$_KD/../process/kit_site.sh" ] && . "$_KD/../process/kit_site.sh"

# cresult <receipt> <out.md>: exit 1 when a Claude call failed or answered nothing; else write its answer.
# Reads a --output-format json receipt or a stream-json log (its last "result" event).
cresult() { pi_only cresult || return 1; python3 - "$1" "$2" <<'PY'
import json, sys
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:
    j = json.loads(t)
except ValueError:
    j = {}
    for ln in t.splitlines():
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and x.get("type") == "result":
            j = x
r = (j.get("result") or "").strip()
sys.exit(1) if j.get("is_error") or not r else open(sys.argv[2], "w").write(r + "\n")
PY
}

# sfin <claude|agy> <stream> <receipt> <out>: a call streams its output to <stream> as it is made (user 12-20: a Carbon answer
# cut at its time limit was lost whole, the quota spent). The last result event becomes <receipt>, as a json receipt was; a call
# with no full answer leaves what it wrote as <out>.partial (first line says so; never read as an answer). The stream goes after a full answer.
sfin() { pi_only sfin || return 1; python3 - "$@" <<'PY'
import json, os, sys
kind, st, rc, out = sys.argv[1:5]
res, buf, last = None, "", ""
try:
    lines = open(st, encoding="utf-8", errors="replace").read().splitlines()
except OSError:
    lines = []
for ln in lines:
    try:
        x = json.loads(ln)
    except ValueError:
        continue
    if not isinstance(x, dict):
        continue
    if kind == "agy":
        if x.get("event") == "result" and isinstance(x.get("result"), dict):
            res = x["result"]
        u = x.get("step_update") or {}
        if u.get("step_type") == "agent_response" and u.get("text_delta"):
            if u.get("step_index") != last:
                buf, last = "", u.get("step_index")
            buf += u["text_delta"]
    else:
        if x.get("type") == "result":
            res = x
        e = x.get("event") or {}
        if x.get("type") == "stream_event" and e.get("type") == "message_start":
            buf = ""
        if x.get("type") == "stream_event" and (e.get("delta") or {}).get("type") == "text_delta":
            buf += e["delta"].get("text", "")
        if x.get("type") == "assistant":
            t = "".join(c.get("text", "") for c in (x.get("message") or {}).get("content") or [] if isinstance(c, dict) and c.get("type") == "text")
            if t.strip():
                last, buf = t, ""
if res is not None:
    json.dump(res, open(rc, "w"))
ans = (res or {}).get("response" if kind == "agy" else "result")
ok = isinstance(ans, str) and ans.strip() and not (res or {}).get("is_error") and str((res or {}).get("status") or "SUCCESS").upper() in ("SUCCESS", "OK")
if ok:
    os.remove(st)
else:
    part = (buf or (last if kind != "agy" else "")).strip()
    if part:
        open(out + ".partial", "w", encoding="utf-8").write(f"PARTIAL: the call ended before its answer was finished ({st}).\n\n{part}\n")
PY
}

# track <name> [out] [pid]: register a background process (default $!) for scripts/watch.py.
# trackd <name> <out> [pid]: the same for a call the PI's next step does not wait on (PROCESS.md "The wait": deferred
# calls wake nobody when they end; they come with the next wake, or wake on a stop marker / after defer_max_min).
# After spawn, $! is empty (python starts the command): pid=$(spawn ...); track <name> <out> "$pid" (261219-1529).
track() { case "${3:-$!}" in ""|*[!0-9]*) echo "track: no pid for $1 ('${3:-$!}'), nothing registered: after spawn use pid=\$(spawn <out> <err> <cmd>); track $1 ${2:-<out>} \"\$pid\"" >&2; return 1;; esac
  mkdir -p process; echo "${3:-$!}$HOST_TAG $1 ${2:-}${4:+ $4}" >> process/calls_running.txt; }
trackd() { local p=${3:-$!}; [ -n "$2" ] || { echo "trackd: needs the output file" >&2; return 1; }; track "$1" "$2" "$p" defer; }

# spawn <out> <err> <cmd...>: start cmd in its own session (survives the end of the PI's Bash call) and print the
# pid of cmd itself (setsid as a command can fork and exit, so its $! is not the call's pid: issue 261207-2056).
spawn() { local o=$1 e=$2; shift 2; python3 -c 'import subprocess, sys
out = open(sys.argv[1], "a")
p = subprocess.Popen(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=out, stderr=out if sys.argv[2] == sys.argv[1] else open(sys.argv[2], "w"),
                     start_new_session=True)
print(p.pid)' "$o" "$e" "$@"; }

# slot [file]: wait until the machine can take another model call (scripts/slots.py: calls, load, memory), then
# start it at low CPU and disk priority (its tools inherit it). Every launcher below goes through it.
SLOTS="${SLOTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/slots.py}"
NOBG="${NOBG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../hooks" 2>/dev/null && pwd)/no-background.py}"   # executor: no background waits
slot() { python3 "$SLOTS" wait ${1:+--touch "$1"}; }
LOW="nice -n 10 ionice -c2 -n7"

# lab_on: the project is in lab mode (scripts/lab.py mode, the kit's one test of it). pi_only <name>: the PI process's own
# machinery (plans, gap search and gates, idea cycles, executors, readings, novelty) refuses to run in lab mode, where
# the researcher owns the investigation (LAB.md: lab.py ideas / run / check / review); one switch, no per-line filters.
lab_on() { [ "$(python3 "$_KD/lab.py" mode 2>/dev/null)" = lab ]; }
pi_only() { lab_on || return 0; echo "$1: PI process only; this project is in lab mode (LAB.md: lab.py ideas, run, check, review)" >&2; return 1; }

# bg <owner> <name> <hours> <cmd...>: start a background helper (a watch loop, queue driver, poller, sync) that is
# not a model call or a run: low priority, its own session, ended after <hours> by `timeout`, registered in
# process/helpers.txt (`pid owner name deadline log`). owner = the experiment it serves (E-0001) or "pi". watch.py
# ends the helpers of a closed experiment, drops dead ones, and reports old unregistered processes of the project.
bg() { local o=$1 n=$2 h=$3 pid; shift 3; mkdir -p process/helpers
  pid=$(spawn "process/helpers/$o-$n.log" "process/helpers/$o-$n.log" timeout --kill-after=60 "${h}h" $LOW "$@") || return 1
  echo "$pid$HOST_TAG $o $n $(( $(date +%s) + h * 3600 )) process/helpers/$o-$n.log" >> process/helpers.txt
  echo "helper $o/$n started: pid $pid, ends by $(date -d "+${h} hours" +%m-%d\ %H:%M)"; }

# framing_check <packet>: a derivation author call (packet = process/derivations/<id>, its task.md written after
# FRAMING_SINCE) needs `Framing source: codex <file>: "<quote>"` or `Framing source: blind <file>` in task.md, the file
# present (PROCESS.md "Framing is not the PI's alone"; issue 261218-1105-subset-4f7c). Other packets pass.
# Written after PLAN_SINCE it also needs `Plan step: <plan id> S<k>` (scripts/plan.py check; PROCESS.md "Joint plan").
FRAMING_SINCE=${FRAMING_SINCE:-"2026-12-18 21:30 +0900"}
PLAN_SINCE=${PLAN_SINCE:-"2026-12-19 04:00 +0900"}
# Written after CHANGES_SINCE: `Changes:` too, the choice its result changes, with an example (a run the user asked for: not)
CHANGES_SINCE=${CHANGES_SINCE:-"2026-12-19 05:30 +0900"}
# A proof review (packet = <derivation>/review_N) of a derivation written after PROOF_SINCE whose block says `design: none`
# needs `Review for: user "<words>" | claim <id> | decision <id>` in task.md (12-16..12-19: 28 of 28 had no supported design).
PROOF_SINCE=${PROOF_SINCE:-"2026-12-20 02:00 +0900"}
PLANPY="${PLANPY:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/plan.py}"
# pk_check <packet> [prompt file]: gives the packet prompts/gap.md when its PROMPT.md names it; refuses a search for gaps or topics, or a ranking of them, under a
# prompt of the PI's own (12-20: four searches with own criteria reported "no gap" while the kit's definition lay unread).
pk_check() { python3 - "$1" "$_KD/../prompts" "${2:-PROMPT.md}" <<'PYEOF'
import re, shutil, subprocess, sys
from pathlib import Path
P, K = Path(sys.argv[1]), Path(sys.argv[2])
f = P / sys.argv[3]
t = f.read_text(errors="replace") if f.is_file() else ""
if "gap.md" in t and (K / "gap.md").is_file() and not (P / "gap.md").exists():
    shutil.copy(K / "gap.md", P / "gap.md")
if "disputes.md" in t and Path("process/disputes.md").is_file() and not (P / "disputes.md").exists():
    shutil.copy("process/disputes.md", P / "disputes.md")                  # the user's open disputes reach every deciding call (user 12-20)
if "Records beyond this folder" in t and Path("CHARTER.md").is_file():       # the model searches the records itself (user 12-20)
    if not (P / "root.txt").exists():
        (P / "root.txt").write_text(str(Path.cwd().resolve()) + "\n")
    if not (P / "index.md").exists():
        sys.path.insert(0, str(K.parent / "scripts")); import plan
        (P / "index.md").write_text(plan.index(Path.cwd().resolve()))
if "tried.md" in t and (Path("knowledge").is_dir() or Path("process").is_dir()):
    if subprocess.run([sys.executable, str(K.parent / "scripts/tried.py"), str(P)]).returncode:
        sys.exit(f"{P}: scripts/tried.py failed, and the prompt names tried.md: fix the record it stops at first")            # what failed or was rejected, nearest to this packet's subject
own = not any(x.read_text(errors="replace").strip()[:1500] in t for x in K.glob("*.md")) and "The script that reads your" not in t[:200]
m = re.search(r"\b(find|suggest|propose|list|choose|pick)\b[^.\n]{0,40}\b(research )?topics?\b|\b(is there|find|search for|give|return|up to|run the)\b[^.\n]{0,40}\bgaps?\b|\bnext (research )?topic\b|\b(deserves?|worth|spend)\b[^.\n]{0,30}"
              r"\bweeks\b|\brank\b[^.\n]{0,40}\b(candidates|topics|gaps)\b|\bgaps?, strongest first", t, re.I)
if own and m and not re.search(r"\battack|objection|write no gaps", t[:1500], re.I) and "derivations" not in P.resolve().parts:
    sys.exit(f"{f}: a search for gaps / topics, or a ranking of them, under a prompt of your own ('{m.group(0)[:60]}') is refused: "
             "`gap \"<topic>\" \"<the user's words>\"` runs it with the kit's definition, scouts and gates (PROCESS.md 'Step 1: Gap search')")
PYEOF
}
framing_check() { lab_on && return 0   # lab mode: no pre-run framing or plan checks
  pk_check "$1" || return 1; python3 - "$1" "$FRAMING_SINCE" "$PLAN_SINCE" "$PLANPY" "$CHANGES_SINCE" "$PROOF_SINCE" <<'PYEOF'
import re, subprocess, sys
from datetime import datetime
from pathlib import Path
P = Path(sys.argv[1])
T = P / "task.md"
if re.match(r"review_\d", P.name) and P.parent.parent.name == "derivations" and (P / "derivation.md").is_file():
    d = P.parent / "derivation.md"
    d = d if d.is_file() else P / "derivation.md"
    none = re.search(r"^\W*design:\s*(?:\{\s*)?(?:\n\s+)?(?:choice:\s*)?[\"']?none\b", d.read_text(errors="replace"), re.M)
    asked = any(re.search(r"^\W*Review for:\s*(user\s+\"|claim\s+\S|decision\s+\S)", f.read_text(errors="replace"), re.M)
                for f in (T, P.parent / "task.md") if f.is_file())
    if none and not asked and d.stat().st_mtime >= datetime.strptime(sys.argv[6], "%Y-%m-%d %H:%M %z").timestamp():
        sys.exit(f"derivation {P.parent.name}: its design is none, so no proof review: record it `unreviewed` with its blocker. When something "
                 "rests on the statement itself, add to task.md 'Review for: user \"<words>\" | claim <id> | decision <id>' "
                 "(PROCESS.md 'Step 1: Derivation')")
    sys.exit(0)
if P.parent.name != "derivations" or P.parent.parent.name != "process" or not T.is_file():
    sys.exit(0)
if T.stat().st_mtime < datetime.strptime(sys.argv[2], "%Y-%m-%d %H:%M %z").timestamp():
    sys.exit(0)
m = re.search(r'^\W*Framing source:\s*(codex|blind)\s+(\S+?):?(\s+"[^"]{10,}"|\s*$)', T.read_text(errors="replace"), re.M)
why = ('add to task.md \'Framing source: codex <file>: "<the question as Codex posed it, verbatim>"\' (the agreed plan, a gate or '
       'a reading; PROCESS.md "Framing is not the PI\'s alone")')
if not m:
    sys.exit(f"derivation {P.name}: {why}")
kind, f = m.group(1), m.group(2).strip('"\'')
if kind == "codex" and not m.group(3).strip():
    sys.exit(f"derivation {P.name}: the codex framing source needs the quote: {why}")
root = P.parent.parent.parent
if not any((b / f).is_file() and (b / f).stat().st_size for b in (Path.cwd(), root, P)):
    sys.exit(f"derivation {P.name}: framing source {f} not found or empty")
if T.stat().st_mtime >= datetime.strptime(sys.argv[3], "%Y-%m-%d %H:%M %z").timestamp():
    r = subprocess.run([sys.executable, sys.argv[4], "check", "derivation", str(T.resolve())], cwd=root, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"derivation {P.name}: {r.stderr.strip()}")
if T.stat().st_mtime >= datetime.strptime(sys.argv[5], "%Y-%m-%d %H:%M %z").timestamp():
    t = T.read_text(errors="replace")
    c = re.search(r"^\W*Changes:\s*(.*?)(?=\n\s*\n|\Z)", t, re.M | re.S)
    if not re.search(r"^\W*Plan step:\s*user\b", t, re.M) and not (
            c and len(re.findall(r"->|→", c.group(1))) >= 2 and re.search(r"\bexample:\s*\S.{15,}", c.group(1), re.S)):
        sys.exit(f"derivation {P.name}: add to task.md 'Changes: <the choice>: <outcome> -> <what is chosen> | <outcome> -> <what "
                 "is chosen instead>; example: <one concrete case with its values where the two differ, from the facts>'. No such "
                 "example: no derivation (PROCESS.md 'Step 1: Derivation')")
PYEOF
}
# Read-only calls (scout, gate, review, audit, cross-review): cx (Codex) / cl (Claude) <packet> <out.md> <log|receipt>
cx() { framing_check "$1" || return 1; cxprev "$2"; slot && $LOW codex exec -c web_search=\"live\" -m gpt-6.3-astra -c model_reasoning_effort=medium --sandbox read-only --skip-git-repo-check --json -C "$1" --output-last-message "$2" "Read PROMPT.md and follow it. Read each file once; for large records (.jsonl, HISTORY, indexes, logs, code) grep first and read only the matching lines, never a whole file over 300 lines." < /dev/null > "$3"; cxend $? "${FUNCNAME[0]}" "$@"; }
# cxok <out.md>: exit 1 (and say so) when a Codex answer has no fenced result block (every read-only kit prompt ends
# with one; a prose-only call, e.g. a diff review, checks its own answer instead): a sandbox or start failure
# ("sandbox failed", "paste PROMPT.md") must never pass as an answer. A long answer without a block passes with a note (261219-1529).
# cxprev <out>: a call whose output path already holds a record (a revision of derivation.md) keeps it as <out>.prev;
# cxok then fails when the new answer is under a quarter of it (issue 261217-1824-actquant-8187: a revision's 494 B
# final message replaced the 37 KB derivation) and says where the old text is; a passing answer drops the .prev.
cxprev() { rm -f "$1.prev"; [ -s "$1" ] && mv "$1" "$1.prev"; rm -f "$1"; return 0; }
# cxend <rc> <helper> <its args>: a turn the provider refused (turn.failed, e.g. its prompt filter) leaves an empty answer: asked once
# more; a second refusal writes <answer>.failed with the reason, so the wake says FAILED, not ended (261220-0815)
cxend() { local rc=$1 fn=$2 why; shift 2
  if [ ! -s "$2" ] && grep -qs '"turn.failed"' "$3"; then
    why=$(grep -o '"turn.failed".*' "$3" | tail -1 | grep -o '"message":"[^"]*' | head -1 | cut -c12-)
    if [ -z "${CX_AGAIN:-}" ]; then mv "$3" "$3.failed1"; echo "Codex turn failed (${why:-no reason}): asked once more" >&2; CX_AGAIN=1 "$fn" "$@"; return; fi
    echo "Codex refused twice: ${why:-no reason}; record $3" > "$2.failed"; echo "Codex call failed twice (${why:-no reason}): $2.failed" >&2; return 1; fi
  [ -s "$2" ] || cxpart "$3" "$2"; [ "$rc" = 0 ] && cxok "$2"; }
# cxpart <jsonl> <out>: a Codex call cut before its final message: the messages it did write (its --json stream) go to <out>.partial
cxpart() { python3 - "$1" "$2" <<'PY' 2>/dev/null || true
import json, sys
t = []
for ln in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        x = json.loads(ln)
    except ValueError:
        continue
    i = x.get("item") or {} if isinstance(x, dict) else {}
    if x.get("type") == "item.completed" and i.get("type") == "agent_message" and (i.get("text") or "").strip():
        t.append(i["text"].strip())
if t:
    open(sys.argv[2] + ".partial", "w", encoding="utf-8").write(f"PARTIAL: the call ended before its final message ({sys.argv[1]}).\n\n" + "\n\n".join(t) + "\n")
PY
}
cxok() { if [ -s "$1.prev" ] && [ "$(wc -c < "$1" 2>/dev/null || echo 0)" -lt $(( $(wc -c < "$1.prev") / 4 )) ]; then
  echo "Codex answer $1 is $(wc -c < "$1" 2>/dev/null || echo 0) B, under a quarter of the $(wc -c < "$1.prev") B it replaced (kept as $1.prev): the call likely wrote the file itself and its final message is a summary; the full text is in the call's .jsonl" >&2; return 1; fi
  rm -f "$1.prev"; cxok1 "$1"; }
cxok1() { grep -q '^```' "$1" 2>/dev/null && return 0
  if [ "$(wc -c < "$1" 2>/dev/null || echo 0)" -ge 1500 ] && ! head -c 800 "$1" | grep -qiE 'sandbox|bwrap|paste .*PROMPT\.md'; then
    echo "Codex answer complete, without a fenced block: $1 (fine for prose; a reader that needs the block resumes the same thread for it)" >&2; return 0; fi
  echo "Codex call failed (no result block): $1: $(head -c 200 "$1" 2>/dev/null)" >&2; return 1; }
# cxl: a light Codex call (gpt-6.2-sol, effort low, no web search) for mechanical checks (fix, launch, decision checks)
# cxm / cxmr: gpt-6.2-sol medium with live search, fresh / resumed (prereg reviews, non-decisive audits and re-audits,
# scout repairs, both Codex scout stages since 12-13). astra (cx / cxr) stays only where a result is fixed: value gates, result readings and
# the full-run audit of a verdict whose analysis code is new. The old
# engine measured one astra call at ~10x the plan-window share of one sol call (reference/engine/rloop/models.py).
cxm() { framing_check "$1" || return 1; cxprev "$2"; slot && $LOW codex exec -c web_search=\"live\" -m gpt-6.2-sol -c model_reasoning_effort=medium --sandbox read-only --skip-git-repo-check --json -C "$1" --output-last-message "$2" "Read PROMPT.md and follow it. Read each file once; for large records (.jsonl, HISTORY, indexes, logs, code) grep first and read only the matching lines, never a whole file over 300 lines." < /dev/null > "$3"; cxend $? "${FUNCNAME[0]}" "$@"; }
# big <prev.jsonl>: refuse to resume a Codex thread that has read over 1.5M input tokens (a receipt's usage sums the whole thread, cached included): each resume
# re-reads the whole thread (12-14: a launch recheck chain grew 0.4M -> 3.0M per call, re-gates 0.8M -> 3.0M). Start a
# fresh call on a new packet (the diff, the open issues) instead.
big() { python3 - "$1" <<'PY' || { echo "resume refused: $1 already read over 1.5M input tokens; start a fresh call on a new packet (what changed + the open issues)" >&2; return 1; }
import json, sys
n = 0
for ln in open(sys.argv[1], errors="ignore"):
    try:
        x = json.loads(ln)
    except ValueError:
        continue
    if isinstance(x, dict) and x.get("type") == "turn.completed":
        n += int((x.get("usage") or {}).get("input_tokens", 0))
sys.exit(1 if n > 1_500_000 else 0)
PY
}
cxmr() { pk_check "$1" "${5:-stage2/PROMPT.md}" || return 1; cxprev "$2"; big "$4" || return 1; tid=$(head -1 "$4" | python3 -c 'import json,sys; print(json.load(sys.stdin)["thread_id"])'); slot; (cd "$1" && $LOW codex exec resume -c web_search=\"live\" \
  -m gpt-6.2-sol -c model_reasoning_effort=medium -c sandbox_mode=\"read-only\" --skip-git-repo-check --json -o "$2" \
  "$tid" "Read ${5:-stage2/PROMPT.md} and follow it." < /dev/null > "$3") && cxok "$2"; }
# dtidy / mtidy: tidy process/directives.md / process/memory.md in the background on Sonnet (user 12-15: housekeeping
# is not the PI's model; 12-18: a file has no size cap, but what the Resume shows of it must be whole). The call gets a
# copy in process/tidy/; `directives.py --check[-memory]` verifies every entry line survived (merged originals move
# verbatim to Retired / Archive) and the active part fits the Resume; only then the tidied file replaces the record;
# otherwise process/tidy/check.txt says why and nothing changes. Run when the Resume or --lanes prints `TIDY:`.
_tidy() { local name=$1 rec=$2 flag=$3 T; T=$PWD/process/tidy/$1;   # one folder per kind: dtidy and mtidy together clobbered one (261220-0656)
  mkdir -p "$T" || return 1
  local sha; sha=$(sha256sum "$rec" | cut -c1-16)                  # no second call on an input whose tidy already failed
  if [ -f "$T/$name.failed" ] && [ "$(cat "$T/$name.failed")" = "$sha" ]; then
    echo "${name:0:1}tidy: $rec unchanged since its tidy failed (process/tidy/$name/check.txt): merge by hand"; return 1; fi
  rm -f "$T/$name.new.md" "$T/check.txt" &&
  cp "$rec" "$T/$name.md" && cp "prompts/tidy_$name.md" "$T/PROMPT.md" || return 1
  ( if CL_MODEL=sonnet cl "$T" "$T/$name.new.md" "$T/call.json" > "$T/call.err" 2>&1; then   # cl cds into $T: paths absolute
      if python3 scripts/directives.py "$flag" "$rec" "$T/$name.new.md" > "$T/check.txt" 2>&1; then
        if [ "$(sha256sum "$rec" | cut -c1-16)" = "$sha" ]; then cp "$T/$name.new.md" "$rec"; rm -f "$T/$name.failed"
        else echo "$rec changed while the tidy ran: unchanged, tidied again next time" > "$T/check.txt"; fi
      else echo "$sha" > "$T/$name.failed"; fi
    else echo "call failed (see process/tidy/$name/call.err, call.json): $rec unchanged" > "$T/check.txt"; fi ) > /dev/null 2>&1 &
  track "${name:0:1}tidy" "$T/check.txt"; echo "${name:0:1}tidy started (pid $!): process/tidy/$name/check.txt when done"; }
dtidy() { _tidy directives process/directives.md --check; }
mtidy() { _tidy memory process/memory.md --check-memory; }
# cls / clsr: the Claude read-only call on Sonnet (scout repairs, frontier reader); cl / clr stay Opus (scouts, gates)
cls() { CL_MODEL=sonnet cl "$@"; }
clsr() { CL_MODEL=sonnet clr "$@"; }
# cxs: a light Codex call with live search (gpt-6.2-sol, low) for literature and frontier readers (user 12-12)
cxs() { pk_check "$1" || return 1; cxprev "$2"; slot && $LOW codex exec -c web_search=\"live\" -m gpt-6.2-sol -c model_reasoning_effort=low --sandbox read-only --skip-git-repo-check --json -C "$1" --output-last-message "$2" "Read PROMPT.md and follow it. Read each file once; for large records (.jsonl, HISTORY, indexes, logs, code) grep first and read only the matching lines, never a whole file over 300 lines." < /dev/null > "$3"; cxend $? "${FUNCNAME[0]}" "$@"; }
cxl() { pk_check "$1" || return 1; cxprev "$2"; slot && $LOW codex exec -c web_search=\"disabled\" -m gpt-6.2-sol -c model_reasoning_effort=low --sandbox read-only --skip-git-repo-check --json -C "$1" --output-last-message "$2" "Read PROMPT.md and follow it. Read each file once; for large records (.jsonl, HISTORY, indexes, logs, code) grep first and read only the matching lines, never a whole file over 300 lines." < /dev/null > "$3"; cxend $? "${FUNCNAME[0]}" "$@"; }
RO="--setting-sources user --tools Read,Grep,Glob,WebSearch,WebFetch --allowedTools Read,Grep,Glob,WebSearch,WebFetch --output-format stream-json --verbose --include-partial-messages"
# cstamp <receipt> <start>: add the call's own times, model and folder to a Claude receipt (12-18: receipts had no time,
# so cost.py windowed them by file mtime, which a copy or mass touch resets; $37-$120 a day were counted as untimed).
cstamp() { python3 - "$1" "$2" "${CL_MODEL:-opus}" "$(basename "$(dirname "$1")")" <<'PY' 2>/dev/null || true
import datetime as dt, json, sys
f, s, m, d = sys.argv[1:5]
try:
    j = json.load(open(f))
except (OSError, ValueError):
    sys.exit(0)
if isinstance(j, dict):
    j.update({"timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), "kit_start": s, "kit_model": m, "kit_folder": d})
    json.dump(j, open(f, "w"))
PY
}
# Gemini slot via Antigravity CLI (`agy`, since `@google/gemini-cli` consumer OAuth ended 2026-06-18).
# Off unless kit.json says {"gemini": {"on": true}} (user 12-20: its weekly quota ran out in a day and a half; the old "enabled" key is ignored,
# so an earlier opt-in does not turn it back on). Only Neon (gemini-4-neon-low / -medium) ever runs: every role, any model in kit.json
# becomes gemini-4-neon-medium (user 12-20: no Carbon call of an idea author ever returned an answer). Optional in kit.json: {"gemini":
# {"on": true, "model": "<neon id>", "models": {"<role>": "<neon id>"}, "daily_cap": N, "global_daily_cap": N, "round2": false,
# "roles": ["idea_author", "idea_select", "scout"]}}.
# Returns exit 7 when off, capped, skipped on round2 or binary missing so callers fall back to Claude/Codex.
gcap() { python3 - "${1:-idea_author}" "${2:-check}" "${3:-1}" "${4:-round1}" <<'PY'
import datetime as dt, fcntl, json, os, re, sys
role, mode, rnd = sys.argv[1], sys.argv[2], sys.argv[4]
try:
    need = max(1, int(sys.argv[3]))
    cfg = (json.loads(open("kit.json", encoding="utf-8").read()) if os.path.isfile("kit.json") else {}).get("gemini") or {}
    if not isinstance(cfg, dict) or cfg.get("on") is not True:         # off unless asked for (user 12-20, quota)
        sys.exit(7)
    roles = cfg.get("roles")
    if roles is not None and role not in roles:                         # e.g. ["idea_author", "idea_select"]: no Gemini scout (261220-0502)
        sys.exit(7)
    cap, gcap_all = int(cfg.get("daily_cap", 10**6)), int(cfg.get("global_daily_cap", 10**6))
    dflt = "gemini-4-neon-medium"                                       # Neon for every role (user 12-20)
    model = str((cfg.get("models") or {}).get(role) or cfg.get("model") or dflt)
    if rnd == "round2":
        r2 = cfg.get("round2", True)
        if not r2 or (isinstance(r2, str) and r2.strip().lower() in ("", "false", "0", "none")):
            sys.exit(7)
        if isinstance(r2, str):
            model = r2.strip()
    model = model if re.fullmatch(r"gemini-4-neon-(low|medium)", model) else dflt   # Neon only, medium at most, whatever kit.json says
except (OSError, ValueError, TypeError):
    sys.exit(7)
p = os.path.join(os.environ.get("KIT_GEMINI_USAGE_DIR") or os.path.expanduser("~/.cache/rloop"), f"gemini_usage_{dt.date.today().strftime('%Y%m%d')}.json")
os.makedirs(os.path.dirname(p), exist_ok=True)
with open(p + ".lock", "w", encoding="utf-8") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    try:
        u = json.loads(open(p, encoding="utf-8").read())
    except (OSError, ValueError):
        u = {}
    root = os.path.realpath(os.getcwd())
    n = int(u.get(root, 0))
    tot = sum(int(v) for v in u.values() if isinstance(v, int))
    if cap <= 0 or n + need > cap or tot + need > gcap_all:
        print(f"gemini daily cap reached (project {n}/{cap}, total {tot}/{gcap_all}, need {need})", file=sys.stderr)
        sys.exit(7)
    if mode == "reserve":
        u[root] = n + need
        tmp = p + ".tmp"
        open(tmp, "w", encoding="utf-8").write(json.dumps(u, indent=2) + "\n")
        os.replace(tmp, p)
    print(model)
PY
}
gresult() { python3 - "$1" "$2" <<'PY'
import json, sys
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:
    j = json.loads(t)
except ValueError:
    j = {}
    for ln in t.splitlines():
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and (x.get("response") or x.get("result")):
            j = x
st = str(j.get("status") or "").upper()
bad_st = bool(st) and st not in ("SUCCESS", "OK")
r = (j.get("response") or j.get("result") or "").strip()
sys.exit(1) if bad_st or j.get("error") or j.get("is_error") or not r else open(sys.argv[2], "w", encoding="utf-8").write(r + "\n")
PY
}
# agyro <folder> <agy arguments>: agy where only <folder> (and its own ~/.gemini) can be written. Its --sandbox and --mode plan do not stop its file tool:
# it wrote outside its folder in a test (12-19). Keys and the other models' logins are hidden. No bwrap here -> 7, the call is skipped.
agyro() { local d h=(); d=$(cd "$1" && pwd) || return 1; shift
  bwrap --ro-bind / / true 2>/dev/null || { echo "agyro: no working bwrap here: a Gemini call could write anywhere, skipped" >&2; return 7; }
  for x in "$HOME/.ssh" "$HOME/.codex" "$HOME/.claude"; do [ -d "$x" ] && h+=(--tmpfs "$x"); done
  (cd "$d" && bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs /tmp "${h[@]}" --bind "$HOME/.gemini" "$HOME/.gemini" --bind "$d" "$d" \
    --chdir "$d" --die-with-parent "$GEMINI" "$@"); }
gm() { framing_check "$1" || return 1; local role=${4:-idea_author} rnd=${5:-round1} m s r;
  [ -n "$GEMINI" ] && [ -x "$GEMINI" ] || { echo "gm: agy binary not found (install Antigravity CLI)" >&2; return 7; }
  m=$(gcap "$role" reserve 1 "$rnd") || return $?
  s=$(date -u +%FT%T); slot
  local prompt="Read PROMPT.md and follow it. Read each file once; read only files in this folder${CL_ROOT:+ and the records under $CL_ROOT that PROMPT.md allows}."
  local T=600; case "$role" in idea_author|review) T=1500;; esac     # an author or reviewer that reads the records ran out at 9m30s (261220-0628): the quota was spent, no answer
  GEMINI="$GEMINI" CL_ROOT="${CL_ROOT:-}" timeout $T $LOW bash -c 'source "$0"; d=$1; shift; agyro "$d" "$@"' "$KITSH" "$1" -p "$prompt" ${CL_ROOT:+--add-dir "$CL_ROOT"} \
    --model "$m" --sandbox --disable-slash-commands --print-timeout $((T - 30))s --output-format stream-json < /dev/null > "$3.stream"; r=$?
  sfin agy "$3.stream" "$3" "$2"; CL_MODEL="$m" cstamp "$3" "$s"; [ $r = 0 ] && gresult "$3" "$2"; }
cl() { framing_check "$1" || return 1; local s CL_ROOT=${CL_ROOT:-}; s=$(date -u +%FT%T); [ -z "$CL_ROOT" ] && [ -s "$1/root.txt" ] && grep -qs "Records beyond this folder" "$1/PROMPT.md" && CL_ROOT=$(cat "$1/root.txt"); slot; (cd "$1" && FORCE_PROMPT_CACHING_5M=1 $LOW "$CLAUDE" -p "Read PROMPT.md and follow it. Read each file once; for large records (.jsonl, HISTORY, indexes, logs, code) grep first and read only the matching lines, never a whole file over 300 lines. Read only files in this folder${CL_ROOT:+ and the records under $CL_ROOT that PROMPT.md allows}." \
  ${CL_ROOT:+--add-dir "$CL_ROOT"} \
  --model "${CL_MODEL:-opus}" --effort medium --max-budget-usd "${CL_BUDGET:-5}" $RO < /dev/null > "$3.stream"); local r=$?; sfin claude "$3.stream" "$3" "$2"; cstamp "$3" "$s"; [ $r = 0 ] && cresult "$3" "$2"; }
# resume a finished read-only call with a new message (stage 2 of a scout): same folder, cache reused
clr() { pk_check "$1" "${5:-stage2/PROMPT.md}" || return 1; local s; s=$(date -u +%FT%T); sid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["session_id"])' "$4"); slot; (cd "$1" && \
  FORCE_PROMPT_CACHING_5M=1 $LOW "$CLAUDE" -p "Read ${5:-stage2/PROMPT.md} and follow it." ${CL_ROOT:+--add-dir "$CL_ROOT"} --resume "$sid" --model "${CL_MODEL:-opus}" --effort medium \
  --max-budget-usd "${CL_BUDGET:-5}" $RO < /dev/null > "$3.stream"); local r=$?; sfin claude "$3.stream" "$3" "$2"; cstamp "$3" "$s"; [ $r = 0 ] && cresult "$3" "$2"; }
cxr() { pk_check "$1" "${5:-stage2/PROMPT.md}" || return 1; cxprev "$2"; big "$4" || return 1; tid=$(head -1 "$4" | python3 -c 'import json,sys; print(json.load(sys.stdin)["thread_id"])'); slot; (cd "$1" && $LOW codex exec resume -c web_search=\"live\" \
  -m gpt-6.3-astra -c model_reasoning_effort=medium -c sandbox_mode=\"read-only\" --skip-git-repo-check --json -o "$2" \
  "$tid" "Read ${5:-stage2/PROMPT.md} and follow it." < /dev/null > "$3") && cxok "$2"; }
# cxlr: resume a finished Codex call light (effort low, no search): re-checks that only need what changed
cxlr() { pk_check "$1" "${5:-recheck/PROMPT.md}" || return 1; cxprev "$2"; big "$4" || return 1; tid=$(head -1 "$4" | python3 -c 'import json,sys; print(json.load(sys.stdin)["thread_id"])'); slot; (cd "$1" && $LOW codex exec resume -c web_search=\"disabled\" \
  -m gpt-6.2-sol -c model_reasoning_effort=low -c sandbox_mode=\"read-only\" --skip-git-repo-check --json -o "$2" \
  "$tid" "Read ${5:-recheck/PROMPT.md} and follow it." < /dev/null > "$3") && cxok "$2"; }

# plan <goal id> <your draft.md> [question.md]: Codex writes its own plan for the goal, blind (PROCESS.md "Joint plan").
# Your draft (a ```plan block, prompts/plan.md) comes first and stays outside the packet; plan.py picks the model.
# plan <goal> <draft> [question.md | --because <record>]: the record shows the branch that ended the plan in force (plan.py new)
plan() { pi_only plan || return 1; local o id tier why d q=(); case ${3:-} in "") ;; --because) q=(--because "${4:-}");; *) q=(--question "$3");; esac
  o=$(python3 "$PLANPY" new "$1" "$2" "${q[@]}") || return 1
  read -r id tier why <<< "$o"; d=process/plans/$id; planrun "$tier" "$id" "$PWD/$d" "$PWD/$d/codex.md" "$PWD/$d/codex.jsonl"
  echo "plan $id: Codex ($tier: $why) writes $d/codex.md"; }
planrun() { local t=$1 id=$2 f; case $t in astra) f=cx;; sol-medium) f=cxm;; *) f=cxl;; esac
  track "plan/$id" "$4" "$(KIT_NO_HOOK=1 spawn "$5.err" "$5.err" bash -c 'source "$0"; "$@"' "$KITSH" planone "$f" "$3" "$4" "$5")"; }
# planone <cx|cxm|cxl> <packet> <out> <jsonl>: one plan call; a block plan.py refuses goes back to the same thread once
# with the reason (form only), so nobody edits Codex's plan by hand; its first answer stays as <out>.raw (261219-0304)
planone() { local f=$1 P=$2 o=$3 l=$4 why r; "$f" "$P" "$o" "$l" || return 1
  why=$(python3 "$PLANPY" valid "$o" 2>&1) && return 0
  cp "$o" "$o.raw"; mkdir -p "$P/fix"
  printf '%s\n' "The script that reads your \`\`\`plan block refused it: $why" "Give your whole answer again with exactly that corrected. Change nothing else: same question, steps, order and branches where the reason does not touch them." > "$P/fix/PROMPT.md"
  case $f in cx) r=cxr;; cxm) r=cxmr;; *) r=cxlr;; esac
  if "$r" "$P" "$o" "$l.fix.jsonl" "$l" fix/PROMPT.md && python3 "$PLANPY" valid "$o"; then return 0; fi
  [ -s "$o" ] || cp "$o.raw" "$o"; echo "plan block still refused after one return: $o" >&2; return 1; }
KITSH="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/kit.sh"
# plan_referee <plan id>: the two plans differ: Codex astra decides on both, unnamed
plan_referee() { pi_only plan_referee || return 1; local d=process/plans/$1; python3 "$PLANPY" referee "$1" || return 1
  planrun astra "$1/referee" "$PWD/$d/referee" "$PWD/$d/referee.md" "$PWD/$d/referee.jsonl"; echo "plan $1: referee (astra) writes $d/referee.md"; }

# gap "<topic>" "<the user's words, verbatim>" | "<plan id> S<k>": a gap search, from the map of the best methods to the verdicts, all by script
# (PROCESS.md "Step 1: Gap search"; scripts/gap_search.sh). It ends in scouts/<id>/result.md. gap_go <dir>: go on after a failure.
gap() { pi_only gap || return 1; local B; [ $# -ge 2 ] || { echo "gap \"<topic>\" \"<the user's words>\" | \"<plan id> S<k>\"" >&2; return 1; }
  B=$(python3 scripts/gap.py new "$1" "$2") && gap_go "$B"; }
gap_go() { track "gap/$(basename "$1")" "$1/gap.done" "$(KIT_NO_HOOK=1 spawn "$1/gap.out" "$1/gap.err" bash "$_KD/gap_search.sh" "$1")"
  echo "gap search started: $1/result.md when it ends"; }
# Idea cycle (PROCESS.md "Step 1: Idea cycle"; scripts/idea.py, scripts/idea_cycle.sh; the whole chain runs by itself):
# idea <plan id> S<k>: evidence, two blind authors, selection, trial text. idea_go <id>: go on after a failure.
# idea_again <id>: after a trial nothing won, one changed remedy per author, selected the same way; once.
# idea_appeal <id> <facts.md>: one factual error with its evidence (no preference) back to the referee; before the trial, once.
# idea_advance <id> <reading.md>: the novelty check of the winner that Result reading names, by the model that did not write it.
# review_run <id>: the three blind reviewers of process/review/<id>/ (scripts/review.py starts it; PROCESS.md "Research review"), then the
# merge. Codex astra medium (cx), Claude Opus medium (cl, reads the project root), Gemini Neon medium (gm, role review) when it has a seat.
# lab mode (kit.json): the claude seat is Fable (CL_MODEL, budget 10 USD); every seat ends by 20 min (a hung seat never blocks the next round)
review_run() { local D=process/review/$1 m ran=" " k g pg wd; [ -d "$D" ] || return 1; export CL_ROOT=$PWD
  lab_on && export CL_MODEL=fable CL_BUDGET=10
  for k in 1 2; do                                     # a seat folder made after the start (the user adds one) runs in a second pass
    pg=(); set -m                                      # each seat its own process group: the watchdog ends exactly those
    for m in codex claude gemini; do
      [ -d "$D/$m" ] && [ ! -s "$D/$m/answer.md" ] && [[ "$ran" != *" $m "* ]] || continue; ran="$ran$m "
      case $m in
        codex) { cx "$PWD/$D/codex" "$PWD/$D/codex/answer.md" "$PWD/$D/codex/answer.jsonl" || echo "codex failed" >> "$D/run.log"; } & ;;
        claude) { cl "$PWD/$D/claude" "$PWD/$D/claude/answer.md" "$PWD/$D/claude/answer.json" || echo "claude failed" >> "$D/run.log"; } & ;;
        gemini) { gm "$PWD/$D/gemini" "$PWD/$D/gemini/answer.md" "$PWD/$D/gemini/answer.json" review || echo "gemini failed or capped" >> "$D/run.log"; } & ;;
      esac; pg+=($!)
    done; set +m
    [ ${#pg[@]} -gt 0 ] || continue
    ( trap 'kill $s 2>/dev/null; exit 0' TERM; sleep "${REVIEW_SEAT_S:-1200}" & s=$!; wait $s
      for g in "${pg[@]}"; do kill -- -"$g" 2>/dev/null && echo "seat group $g ended at the time limit" >> "$D/run.log"; done ) > /dev/null 2>&1 & wd=$!
    wait "${pg[@]}"; kill "$wd" 2>/dev/null
  done
  python3 "$_KD/review.py" merge "$1"; }
# novelty <reading.md> "<arm>": a gain over the existing methods (the reading's `gains`) is checked against related work before anything calls it
# new (user 12-20): Codex astra with live search reads the method in the records; an idea-cycle winner keeps idea_advance. process/novelty/<id>/novelty.md
novelty() { pi_only novelty || return 1; local R=$1 a=$2 id N; [ -s "$R" ] && [ -n "$a" ] || { echo "novelty <process/readings/<id>/reading.md> \"<arm>\"" >&2; return 1; }
  id=$(basename "$(dirname "$R")")-$(printf '%s' "$a" | tr -cs 'A-Za-z0-9' '-' | cut -c1-30); id=${id%-}; N=process/novelty/$id
  [ ! -s "$N/novelty.md" ] || { echo "novelty: $N/novelty.md exists" >&2; return 1; }
  mkdir -p "$N" && cp "$R" "$N/reading.md" && cp CHARTER.md prompts/novelty.md "$N/" && mv "$N/novelty.md" "$N/PROMPT.md" && printf 'Arm: %s\nReading: %s\n' "$a" "$R" > "$N/arm.md" || return 1
  python3 "$_KD/directives.py" all > "$N/directives.md" 2>/dev/null || echo "(none)" > "$N/directives.md"
  cx "$PWD/$N" "$PWD/$N/novelty.md" "$PWD/$N/novelty.jsonl" & track "novelty/$id" "$PWD/$N/novelty.md"; }
idea() { pi_only idea || return 1; local i; i=$(python3 "$_KD/idea.py" new "$@") || return 1; idea_go "$i"; }
idea_again() { pi_only idea_again || return 1; local i; i=$(python3 "$_KD/idea.py" again "$@") || return 1; idea_go "$i"; }
idea_refresh() { python3 "$_KD/idea.py" refresh "$1" && idea_go "$1"; }
idea_go() { local d=process/ideas/$1; rm -f "$d/cycle.done"
  track "idea/$1" "$d/cycle.done" "$(KIT_NO_HOOK=1 spawn "$d/cycle.err" "$d/cycle.err" bash "$_KD/idea_cycle.sh" "$1")"; echo "idea cycle $1 started: $d/cycle.done when it ends"; }
idea_appeal() { pi_only idea_appeal || return 1; local d=process/ideas/$1 A=$PWD/process/ideas/$1 w x; w=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["used"])' "$d/selector.json" 2>/dev/null || echo sol)
  x=json; [ "$w" = sol ] && x=jsonl                                # the appeal goes to the model that selected
  [ -s "$2" ] && [ -s "$d/select.$x" ] || { echo "idea_appeal <id> <facts.md>, after a selection" >&2; return 1; }
  [ ! -e "$d/appeal.md" ] || { echo "one appeal per selection" >&2; return 1; }
  [ "$w" != gemini ] || gcap idea_select check >/dev/null 2>&1 || { echo "the selection was Gemini's and Gemini is off now: no appeal" >&2; return 1; }
  ! grep -lsq "^Basis: selection $d\$" experiments/*/calls/exec_p*.PROMPT.md || { echo "its trial has a brief already" >&2; return 1; }
  cp "$2" "$d/appeal.md"; mkdir -p "$d/pk_select/appeal"; cp "$2" "$d/pk_select/appeal/facts.md"; cp prompts/idea_appeal.md "$d/pk_select/appeal/PROMPT.md"
  cp "$d/select.md" "$d/select_before_appeal.md"; mv "$d/select.$x" "$d/select_before_appeal.$x"; rm -f "$d/trial.md"
  if idea_sel "$A/pk_select" "$w" "$A/select.md" "$A/select_before_appeal.$x" appeal/PROMPT.md; then idea_go "$1"
  else cp "$d/select_before_appeal.md" "$d/select.md"; cp "$d/select_before_appeal.$x" "$d/select.$x"; python3 "$_KD/idea.py" trial "$1"
    echo "the appeal call failed: the selection stands" >&2; return 1; fi; }
# idea_sel <pk_select> <sol|sonnet|gemini> <select.md> [<earlier record> <follow-up prompt, relative>]: one selection call (record select.jsonl for
# sol, select.json otherwise). A follow-up resumes the selector's thread; Gemini cannot resume: a fresh call with the packet, its earlier answer and the follow-up.
idea_sel() { local P=$1 w=$2 o=$3 prev=${4:-} f=${5:-} G x=json; [ "$w" = sol ] && x=jsonl
  case $w in
    sol) if [ -n "$prev" ]; then cxmr "$P" "$o" "${o%.md}.$x" "$prev" "$f"; else cxm "$P" "$o" "${o%.md}.$x"; fi ;;
    sonnet) if [ -n "$prev" ]; then clsr "$P" "$o" "${o%.md}.$x" "$prev" "$f"; else cls "$P" "$o" "${o%.md}.$x"; fi ;;
    gemini) if [ -z "$prev" ]; then gm "$P" "$o" "${o%.md}.$x" idea_select; return; fi
      G=$P/again; rm -rf "$G"; mkdir -p "$G"; find "$P" -maxdepth 1 -type f -name '*.md' ! -name PROMPT.md -exec cp {} "$G"/ \;
      [ "$(dirname "$f")" = . ] || cp "$P/$(dirname "$f")"/* "$G"/ 2>/dev/null; cp "$o" "$G/earlier_answer.md"
      { cat "$P/PROMPT.md"; printf '\n# Follow-up to your earlier answer (earlier_answer.md)\n\n'; cat "$P/$f"; } > "$G/PROMPT.md"
      gm "$G" "$o" "${o%.md}.$x" idea_select ;;
    *) echo "idea_sel: no selector $w" >&2; return 2 ;;
  esac; }
idea_advance() { pi_only idea_advance || return 1; local d=$PWD/process/ideas/$1 w; w=$(python3 "$_KD/idea.py" pack "$1" advance "$2") || return 1
  if [ "$w" = codex ]; then cx "$d/pk_advance" "$d/advance.md" "$d/advance.jsonl"; else CL_ROOT=$PWD cl "$d/pk_advance" "$d/advance.md" "$d/advance.json"; fi; }

# ex <E> <N> [model=sonnet|opus] [cap=10 USD] [effort=medium; opus never above medium]: start executor call N of experiment E in the background
# from calls/exec_N.PROMPT.md. N = pN is a probe call (no lock needed); any other N needs a passed lock. opus runs only
# with the brief's `Executor: opus — <reason>` line (else sonnet); haiku means sonnet at effort low.
# It streams events to calls/exec_N.jsonl (watch.py sees a call that stops writing) and registers itself. It returns
# at once; when the machine is busy the call waits for a slot in the background (its .err says so).
# Probe brief checks (PROCESS.md "Step 3: Probe"; history in docs/PROCESS_history.md). In Python: in a Claude Code
# shell `find` is a function that runs bfs, which rejects "+0900" dates; the old find-based count was 0 there, so no
# check ran from 12-16 to 12-17 (actquant E-0128 p48-p79). Any error refuses the launch.
#   later probe (another brief of E written after PROBE_SINCE): `Already measured:`; from the fifth on `Plan:`
#   written after BASIS_SINCE: `Basis: reading <process/readings/<id>>` (its reading.md newer than every result) |
#     `committed <exec_pK.PROMPT.md>` (written before the newest result; after READ_SINCE every result read too) | `review <file>` | `retry <exec_pK.PROMPT.md>`
#   written after NEXT_SINCE: every probe `Stop if:`, `Analysis:` and `Derivation: <id> A<k> | note <dir> | none — <why>`
#     (`Resolves:` counts as the first form; the derivation dir or the note's note.md must exist); a reading basis also
#     comes from the plan (below; before PLAN_SINCE `Follows: next` or `Differs: process/decisions_calls/<id>`), and no
#     other brief of E names that reading.
#   written after PLAN_SINCE, every probe but a retry: `Plan step: <plan id> S<k> | user: "<words>"` (scripts/plan.py
#     check: agreed, in force, right kind, the step the reading's result leads to); it replaces Follows / Differs.
#   written after ADDED_SINCE, a First test brief ("First test" in its first lines, or a Basis review of a scouts/ gate):
#     `Added: none | <choices not in either gate's design>`; an addition marked [verdict] names
#     process/plans/<id> with its plan.md (older: process/decisions_calls/<id>).
#   written after PRED_SINCE, a First test brief: `Prediction: <model vs rival, precision> | none — <the missing fact>`.
#   written after CONTEST_SINCE, any brief with a `Contrast:` line: `Prediction: <ours> vs <the strongest baseline>`, or
#     `Prediction: none — feasibility: <the fact>`.
#   written after OWN_SINCE, any brief with a `Contrast:` line: `Contribution: new — <what it decides differently> vs
#     <the closest existing method>; source: <review / gate / consult file>` (that file exists, its design not none) | `existing — <its name>` | `none — <why>`.
#   `Basis: selection process/ideas/<id>` is an idea cycle's trial; where kit.json turns the idea cycle on, every other brief has
#     `Method: unchanged — <existing method(s), file>; <what the number decides>` (scripts/idea.py check).
#   written after RETRY_SINCE, `Basis: retry`: `Failed because: <cause and evidence | unknown: <checked>>; changed: <what>`.
PROBE_SINCE=${PROBE_SINCE:-"2026-12-16 09:30 +0900"}
BASIS_SINCE=${BASIS_SINCE:-"2026-12-17 21:00 +0900"}
NEXT_SINCE=${NEXT_SINCE:-"2026-12-18 00:00 +0900"}
ADDED_SINCE=${ADDED_SINCE:-"2026-12-18 02:00 +0900"}
PRED_SINCE=${PRED_SINCE:-"2026-12-18 03:00 +0900"}
CONTEST_SINCE=${CONTEST_SINCE:-"2026-12-18 23:00 +0900"}
OWN_SINCE=${OWN_SINCE:-"2026-12-19 03:00 +0900"}
READ_SINCE=${READ_SINCE:-"2026-12-19 03:00 +0900"}
RETRY_SINCE=${RETRY_SINCE:-"2026-12-19 18:00 +0900"}
DIET_SINCE=${DIET_SINCE:-"2026-12-19 19:00 +0900"}
PREFLIGHT_SINCE=${PREFLIGHT_SINCE:-"2026-12-19 22:30 +0900"}
# Every brief written after RES_SINCE: `Resources:` (GPUs, peak storage against free space, the call's GPU-hours against the cap):
# scripts/budget.py check refuses a GPU another open run or running call holds, too little space, a sum over the cap.
RES_SINCE=${RES_SINCE:-"2026-12-20 02:00 +0900"}
res_check() { pi_only res_check || return 1; local B="$1/calls/exec_$2.PROMPT.md" why
  [ -f "$B" ] && [ "$(stat -c %Y "$B")" -ge "$(date -d "$RES_SINCE" +%s)" ] || return 0
  why=$(python3 "$_KD/budget.py" check "$B" 2>&1) || { echo "ex: $2 of $(basename "$1") refused: $why (PROCESS.md 'Step 3: Probe', Preflight)" >&2; return 1; }; echo "$why" >&2; }
probe_check() { pi_only probe_check || return 1; python3 - "$1" "$2" "$PROBE_SINCE" "$BASIS_SINCE" "$NEXT_SINCE" "$ADDED_SINCE" "$PRED_SINCE" "$CONTEST_SINCE" "$OWN_SINCE" "$READ_SINCE" "$PLAN_SINCE" "$PLANPY" "$RETRY_SINCE" "$DIET_SINCE" "$PREFLIGHT_SINCE" <<'PYEOF'
import re, subprocess, sys
from datetime import datetime
from pathlib import Path
D, pid = Path(sys.argv[1]), sys.argv[2]
ts = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M %z").timestamp()
probe_since, basis_since, next_since, added_since, pred_since, contest_since, own_since, read_since, plan_since = map(ts, sys.argv[3:12])
diet_since = ts(sys.argv[14])
B = D / "calls" / f"exec_{pid}.PROMPT.md"
if not B.is_file():
    sys.exit(0)
text = B.read_text(errors="replace")
r = subprocess.run([sys.executable, str(Path(sys.argv[12]).with_name("idea.py")), "check", str(B)], capture_output=True, text=True)
if r.returncode:                                 # a run of a method that no idea cycle selected (user 12-19), a retry too
    sys.exit(f"ex: probe {pid} of {D.name} refused: {r.stderr.strip()}")
line = lambda key, t=text: re.search(rf"^\W*{key}:\s*(.*)$", t, re.M)
def refuse(msg):
    sys.exit(f"ex: probe {pid} of {D.name} refused: {msg} (PROCESS.md 'Step 3: Probe')")
others = [f for f in (D / "calls").glob("exec_p*.PROMPT.md") if f.name != B.name]
n = sum(f.stat().st_mtime >= probe_since for f in others)
new = B.stat().st_mtime >= next_since
plan_adv = None                                  # a start comes from the agreed plan (user 12-19); a retry repeats one that did
if B.stat().st_mtime >= plan_since and not re.search(r"^\W*Basis:\s*retry\b", text, re.M):
    r = subprocess.run([sys.executable, sys.argv[12], "check", "probe", str(B)], capture_output=True, text=True)
    if r.returncode:
        refuse(r.stderr.strip())
    plan_adv = r.stdout.strip()
slim = B.stat().st_mtime >= diet_since and (plan_adv not in (None, "", "user", "none") or bool(re.search(r"^\W*Basis:\s*retry\b", text, re.M)))  # the agreed plan, or the brief retried, holds the reasons
if new and not line("Stop if"):
    refuse("add 'Stop if: <the result of the cheap first step, or the data in hand, that cancels each later stage, a full "
           "evaluation included>'")
if B.stat().st_mtime >= ts(sys.argv[15]) and not re.search(r"^\W*Basis:\s*retry\b", text, re.M):
    pf = line("Preflight")
    if not pf or not re.match(r"(first stage|none)\b.{15,}|ran\s+\S+.{10,}", pf.group(1).strip()):
        refuse("add 'Preflight: first stage — <the one unit that goes through the whole path to the final number, on which machine and "
               "environment, what it must show>' | 'ran <file> — <same machine, environment and path>' | 'none — <why no path can fail: "
               "stored numbers only>'")
    if pf.group(1).split()[0] == "ran":
        r = pf.group(1).split()[1].strip("`,;")
        if not any((c / r).is_file() for c in (Path("."), D, D / "results/probes")):
            refuse(f"Preflight: {r} not found")
if new and not slim and not line("Analysis"):
    refuse("add 'Analysis: <what already follows from the definitions, earlier results, derivations and limiting cases; "
           "the one quantity still unknown that this probe measures>'")
if new and not slim:
    dv = line("Derivation") or line("Resolves")
    if not dv:
        refuse("add 'Derivation: <derivation id> A<k> | note <process/notes/id> | none — <why no derivation or note bears "
               "on this question>'")
    arg = dv.group(1).strip()
    kind = arg.split()[0] if arg else ""
    if kind == "none":
        if len(re.sub(r"^none\W*", "", arg)) < 10:
            refuse("'Derivation: none' needs its reason")
    elif kind == "note":
        nd = arg.split()[1] if len(arg.split()) > 1 else ""
        nf = Path(nd) / "note.md" if Path(nd).is_dir() else Path(nd)
        if not nd or not nf.is_file() or nf.stat().st_size == 0:
            refuse(f"Derivation note {nd} has no note.md yet (PROCESS.md 'Step 1: Derivation', analysis note)")
    elif not (Path("process/derivations") / kind.rstrip(",;")).is_dir():
        refuse(f"Derivation {kind} not found in process/derivations/")
first_test = ("First test" in "\n".join(text.splitlines()[:3])
              or re.search(r"^\W*Basis:\s*review\s+\S*scouts/\S*gate", text, re.M))
if first_test and B.stat().st_mtime >= added_since:
    ad = line("Added")
    if not ad:
        refuse("a First test brief needs 'Added: none | <each choice not in either gate's design line>' (an addition "
               "that can change the result marked [verdict], naming the agreed plan that makes it)")
    if "[verdict]" in ad.group(1):
        rv = re.search(r"process/(decisions_calls|plans)/[\w.-]+", ad.group(1))
        f = Path(rv.group(0)) / ("plan.md" if rv.group(1) == "plans" else "review.md") if rv else None
        if not f or not f.is_file() or f.stat().st_size == 0:
            refuse("an Added [verdict] choice needs the agreed plan that makes it: name process/plans/<id> "
                   "(with its plan.md) on the Added line (PROCESS.md 'Step 1: First test and PARK')")
if first_test and B.stat().st_mtime >= pred_since:
    pr = line("Prediction")
    if not pr:
        refuse("a First test brief needs 'Prediction: <the model's predicted value and source> vs <the rival's>; <units> "
               "give SE <x>' or 'Prediction: none — <the one missing fact it measures>' (PROCESS.md 'Step 1: First test')")
    if re.match(r"none\b", pr.group(1).strip()) and len(re.sub(r"^none\W*", "", pr.group(1).strip())) < 10:
        refuse("'Prediction: none' needs the missing fact it measures")
if line("Contrast") and B.stat().st_mtime >= contest_since:
    pr = line("Prediction")
    p = pr.group(1).strip() if pr else ""
    if not (re.search(r"\bvs\.?\b", p) and not re.match(r"none\b", p)) and not re.match(r"none\W+feasibility\b", p):
        refuse("a contest (a 'Contrast:' line) states both sides in advance: 'Prediction: <ours: value, interval, "
               "inequality or rank, and its source> vs <the strongest baseline at equal resources: ...>' "
               "('Prediction: none — feasibility: <the fact>' only for a feasibility fact) (PROCESS.md 'Step 1: First test')")
if line("Contrast") and B.stat().st_mtime >= own_since:
    co = line("Contribution")
    c = co.group(1).strip() if co else ""
    if not (re.match(r"new\b.{10,}\bvs\.?\s+\S", c) or re.match(r"(existing|none)\b\W+\w.{2,}", c)):
        refuse("a contest says whose method it tests: 'Contribution: new — <what ours decides differently> vs <the closest "
               "existing method>; source: <the review, gate or consult file that found it distinct>' | 'existing — <the method's name>' | 'none — <why it is measured>' (PROCESS.md 'Portfolio')")
    if c.startswith("new"):
        sm = re.search(r"source:\s*`?([^\s`;,)]+)", c)
        sf = Path(sm.group(1)) if sm else None
        if not sf or not sf.is_file() or sf.stat().st_size == 0:
            refuse("'Contribution: new' needs 'source: <file>': the proof review, gate or consult that found the method "
                   "distinct, not the PI's own word (PROCESS.md 'Portfolio')")
        if re.search(r"^\W*design:\s*[\"']?none\b", sf.read_text(errors="replace"), re.M):
            refuse(f"{sf} says 'design: none': no method of ours follows from it; ours is none, go back to theory "
                   "(PROCESS.md 'Portfolio')")
if n >= 1 and not line("Already measured"):
    refuse("an earlier probe ran; add 'Already measured: <earlier probe files, what each answered, the fact they leave open>'")
if n >= 4 and not line("Plan"):
    refuse("probe 5+ of one experiment needs a 'Plan:' line (the facts still open, one call for all, what each answer changes)")
if n < 1 or B.stat().st_mtime < basis_since:
    sys.exit(0)
why = ("add 'Basis: reading <process/readings/id> | committed <exec_pK.PROMPT.md> | review <file> | retry "
       "<exec_pK.PROMPT.md>' (the next step comes from a Codex reading of the last results, or was fixed before them)")
m = re.search(r"^\W*Basis:\s*(reading|committed|review|retry|selection)\s+(\S+)", text, re.M)
m = re.search(r"^\W*Basis:\s*(retry)\s+(\S+)", text, re.M) or m     # a repeated trial holds both lines
if not m:
    refuse(f"no Basis line; {why}")
kind, ref = m.groups()
newest = max((f.stat().st_mtime for f in (D / "results" / "probes").glob("p*.md")), default=0)
if kind == "selection":                          # checked by idea.py above
    sys.exit(0)
def find(r):
    for c in (Path(r), D / r, D / "calls" / r, D / "calls" / Path(r).name):
        if c.exists():
            return c
pend = lambda r: re.search(r"\bpending\b", (r.read_text(errors="replace").splitlines() or [""])[0], re.I)
if kind == "reading":
    f = find(ref)
    f = f / "reading.md" if f and f.is_dir() else f
    if not f or not f.is_file() or f.stat().st_size == 0:
        refuse(f"Basis reading {ref} has no reading.md yet; {why}")
    if f.stat().st_mtime < newest:               # parallel readings (261218-0215): a later result read by its own reading is read
        rd = f.parent.parent
        unread = [r.stem for r in (D / "results" / "probes").glob("p*.md") if r.stat().st_mtime > f.stat().st_mtime
                  and not pend(r)                # a running probe's placeholder is no result yet (261218-0227)
                  and not any(g.stat().st_mtime >= r.stat().st_mtime and g.stat().st_size > 0
                              for g in rd.glob(f"{D.name}-*/reading.md")
                              if r.stem in re.split(r"[-_]", g.parent.name[len(D.name) + 1:]))]
        if unread:
            refuse(f"a probe result is newer than reading {ref} and has no reading of its own ({', '.join(sorted(unread))}): "
                   "read it first (one reading for every result since the last)")
    if new:
        name = f.parent.name                     # the reading's folder: every reading file is reading.md (issue 261217-2319)
        twin = [o.name for o in others if o.stat().st_mtime >= next_since and re.search(
            rf"^\W*Basis:\s*reading\s+(\S*/)?{re.escape(name)}(/reading\.md)?/?\s", o.read_text(errors="replace") + "\n", re.M)]
        if twin:
            refuse(f"reading {ref} is already the basis of {twin[0]}: one reading, one next step; a further step needs "
                   "a new reading")
        if plan_adv:                             # the step comes from the plan, checked above
            pass
        elif line("Follows") and re.match(r"next\b", line("Follows").group(1)):
            pass
        elif line("Differs"):
            r = line("Differs").group(1).split()[0] if line("Differs").group(1).split() else ""
            rv = find(r)
            rv = rv / "review.md" if rv and rv.is_dir() else rv
            if not rv or not rv.is_file() or rv.stat().st_size == 0:
                refuse(f"Differs: {r} has no review.md: a step other than the reading's next needs a Codex decision "
                       "review on the difference first (PROCESS.md 'Result reading')")
        else:
            refuse("a reading basis needs 'Follows: next' (the reading's next step) or 'Differs: process/decisions_calls/<id>' "
                   "(a Codex decision review on the difference, run first)")
elif kind in ("committed", "retry"):
    f = find(ref)
    if not f or f.resolve() == B.resolve():
        refuse(f"Basis {kind} {ref} not found in {D}/calls; {why}")
    prev = D / "results" / "probes" / (f.name.split(".")[0][5:] + ".md")
    launched = prev.is_file() and (re.findall(r"^\W*status:\s*(\w+)", prev.read_text(errors="replace"), re.M) or [""])[-1] == "launched"
    if kind == "retry" and B.stat().st_mtime >= ts(sys.argv[13]) and not launched:     # finishing a launched call is no failure (261220-0638)
        fb = line("Failed because")
        if not fb or not re.search(r"\w.{9,};\s*changed:\s*\S.{2,}", fb.group(1)):
            refuse("a retry needs 'Failed because: <the cause and its evidence file | unknown: <what was checked>>; changed: "
                   "<what differs now>'")
    if kind == "committed" and f.stat().st_mtime > newest > 0:
        refuse(f"{ref} was written after the newest result: not committed before it")
    if kind == "committed" and B.stat().st_mtime >= read_since:          # a fixed branch is read too (user 12-18)
        seen = max((g.stat().st_mtime for g in Path("process/readings").glob(f"{D.name}-*/reading.md")
                    if g.stat().st_size > 0), default=0)
        unread = sorted(r.stem for r in (D / "results" / "probes").glob("p*.md") if r.stat().st_mtime > seen and not pend(r))
        if unread:
            refuse(f"no Codex reading yet of {', '.join(unread)}: a committed step also waits for the reading that says the "
                   "result is the branch it was fixed for (PROCESS.md 'Result reading')")
elif not find(ref):
    refuse(f"Basis review {ref} not found; {why}")
PYEOF
}
ex() { pi_only ex || return 1; local D=experiments/$1 M=${3:-sonnet} C=${4:-10} X=${5:-medium} pid
  [ "$M" = haiku ] && M=sonnet && X=low          # no-code calls: Sonnet at low effort (user 12-12: not Haiku)
  # Opus only with the brief's reason line (PROCESS step 5: `untestable:` new code no test can check, or the same failure twice /
  # an audit logic finding); otherwise Sonnet (12-12: 98 of 170 executor calls ran on Opus, 4x Sonnet's cost).
  if [ "$M" = opus ] && ! grep -qiE '^\W*Executor: *opus *[—-]+ *(untestable:|same failure|audit finding)' "$D/calls/exec_$2.PROMPT.md" 2>/dev/null; then
    echo "ex: no 'Executor: opus — untestable: <why no test can check it> | same failure ... | audit finding ...' line in the brief: running sonnet (code a test checks is the Sonnet tier)" >&2; M=sonnet; fi
  [ "$M" = opus ] && case "$X" in low|medium) ;; *) echo "ex: opus at effort '$X' refused: a top model runs at medium at most (PROCESS.md \"Effort cap\"): running medium" >&2; X=medium;; esac
  case "$2" in p[0-9]*) probe_check "$D" "$2" || return 1;; *) python3 "$(dirname "$SLOTS")/packet.py" --lock-ok "$D" || return 1
    [ -f "$D/prereg.md" ] || [ ! -f "$D/calls/exec_$2.PROMPT.md" ] || python3 "$_KD/idea.py" check "$D/calls/exec_$2.PROMPT.md" || return 1;; esac   # runs need a passed lock
  res_check "$D" "$2" || return 1
  case "$CLAUDE" in */*) ;; ?*) CLAUDE=$(command -v "$CLAUDE" || echo "$CLAUDE");; esac
  [ -f "$CLAUDE" ] && [ -x "$CLAUDE" ] || { echo "ex: no Claude binary on this machine ('$CLAUDE'): set it in process/sites.md" >&2; return 1; }
  : > "$D/calls/exec_$2.jsonl"
  pid=$(KIT_NO_HOOK=1 spawn "$D/calls/exec_$2.jsonl" "$D/calls/exec_$2.err" bash -c \
    'python3 "$0" wait --touch "$1" && shift && printf "{\"type\": \"kit_start\", \"timestamp\": \"%s\"}\n" "$(date -u +%FT%T)" && exec nice -n 10 ionice -c2 -n7 "$@"' "$SLOTS" "$D/calls/exec_$2.jsonl" "$CLAUDE" -p \
    "Read $D/calls/exec_$2.PROMPT.md and follow it." --model "$M" --effort "$X" --setting-sources user \
    --max-budget-usd "$C" --permission-mode dontAsk --tools Read,Grep,Glob,Edit,Write,Bash \
    --allowedTools Read,Grep,Glob,Edit,Write,Bash --output-format stream-json --verbose \
    --settings "{\"hooks\":{\"PreToolUse\":[{\"matcher\":\"*\",\"hooks\":[{\"type\":\"command\",\"command\":\"python3 $NOBG\"}]}]}}") || return 1
  track "$1/exec_$2" "$D/calls/exec_$2.jsonl" "$pid"; echo "exec_$2 of $1 started: pid $pid"; }
