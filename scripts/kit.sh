# Shell helpers for the lab researcher and the kit's own calls (no decisions). Use: `source scripts/kit.sh` from the project root
# in the Bash call that needs them (shell functions do not survive between Bash calls).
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
cresult() { python3 - "$1" "$2" <<'PY'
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
sfin() { python3 - "$@" <<'PY'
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

# track <name> [out] [pid]: register a background process (default $!) in process/calls_running.txt (the hourly check and
# the idle line read it). After spawn, $! is empty (python starts the command): pid=$(spawn ...); track <name> <out> "$pid" (261219-1529).
track() { case "${3:-$!}" in ""|*[!0-9]*) echo "track: no pid for $1 ('${3:-$!}'), nothing registered: after spawn use pid=\$(spawn <out> <err> <cmd>); track $1 ${2:-<out>} \"\$pid\"" >&2; return 1;; esac
  mkdir -p process; echo "${3:-$!}$HOST_TAG $1 ${2:-}${4:+ $4}" >> process/calls_running.txt; }

# spawn <out> <err> <cmd...>: start cmd in its own session (survives the end of the Bash call) and print the
# pid of cmd itself (setsid as a command can fork and exit, so its $! is not the call's pid: issue 261207-2056).
spawn() { local o=$1 e=$2; shift 2; python3 -c 'import subprocess, sys
out = open(sys.argv[1], "a")
p = subprocess.Popen(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=out, stderr=out if sys.argv[2] == sys.argv[1] else open(sys.argv[2], "w"),
                     start_new_session=True)
print(p.pid)' "$o" "$e" "$@"; }

# slot [file]: wait until the machine can take another model call (scripts/slots.py: calls, load, memory), then
# start it at low CPU and disk priority (its tools inherit it). Every launcher below goes through it.
SLOTS="${SLOTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/slots.py}"
slot() { python3 "$SLOTS" wait ${1:+--touch "$1"}; }
LOW="nice -n 10 ionice -c2 -n7"
# bg <owner> <name> <hours> <cmd...>: start a background helper (a watch loop, queue driver, poller, sync) that is
# not a model call or a run: low priority, its own session, ended after <hours> by `timeout`, registered in
# process/helpers.txt (`pid owner name deadline log`). owner = the experiment it serves (E-0001) or "pi". watch.py
# ends the helpers of a closed experiment, drops dead ones, and reports old unregistered processes of the project.
bg() { local o=$1 n=$2 h=$3 pid; shift 3; mkdir -p process/helpers
  pid=$(spawn "process/helpers/$o-$n.log" "process/helpers/$o-$n.log" timeout --kill-after=60 "${h}h" $LOW "$@") || return 1
  echo "$pid$HOST_TAG $o $n $(( $(date +%s) + h * 3600 )) process/helpers/$o-$n.log" >> process/helpers.txt
  echo "helper $o/$n started: pid $pid, ends by $(date -d "+${h} hours" +%m-%d\ %H:%M)"; }

# Read-only calls: cx (Codex astra medium) / cxs (Codex sol low, live search) / cl (Claude; CL_MODEL, default opus) / gm (Gemini)
# <packet> <out.md> <log|receipt>: the packet is a folder with PROMPT.md and what it needs; the answer goes to <out.md>.
cx() { cxprev "$2"; slot && $LOW codex exec -c web_search=\"live\" -m gpt-6.3-astra -c model_reasoning_effort=medium --sandbox read-only --skip-git-repo-check --json -C "$1" --output-last-message "$2" "Read PROMPT.md and follow it." < /dev/null > "$3"; cxend $? "${FUNCNAME[0]}" "$@"; }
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
cxs() { cxprev "$2"; slot && $LOW codex exec -c web_search=\"live\" -m gpt-6.2-sol -c model_reasoning_effort=low --sandbox read-only --skip-git-repo-check --json -C "$1" --output-last-message "$2" "Read PROMPT.md and follow it." < /dev/null > "$3"; cxend $? "${FUNCNAME[0]}" "$@"; }
# dtidy / mtidy: tidy process/directives.md / process/memory.md in the background on Sonnet (user 12-15: housekeeping
# is not the researcher's model; 12-18: a file has no size cap, but what the Resume shows of it must be whole). The call gets a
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
gm() { local role=${4:-idea_author} rnd=${5:-round1} m s r;
  [ -n "$GEMINI" ] && [ -x "$GEMINI" ] || { echo "gm: agy binary not found (install Antigravity CLI)" >&2; return 7; }
  m=$(gcap "$role" reserve 1 "$rnd") || return $?
  s=$(date -u +%FT%T); slot
  local prompt="Read PROMPT.md and follow it. Read each file once; read only files in this folder${CL_ROOT:+ and the records under $CL_ROOT that PROMPT.md allows}."
  local T=600; case "$role" in idea_author|review) T=1500;; esac     # an author or reviewer that reads the records ran out at 9m30s (261220-0628): the quota was spent, no answer
  GEMINI="$GEMINI" CL_ROOT="${CL_ROOT:-}" timeout $T $LOW bash -c 'source "$0"; d=$1; shift; agyro "$d" "$@"' "$KITSH" "$1" -p "$prompt" ${CL_ROOT:+--add-dir "$CL_ROOT"} \
    --model "$m" --sandbox --disable-slash-commands --print-timeout $((T - 30))s --output-format stream-json < /dev/null > "$3.stream"; r=$?
  sfin agy "$3.stream" "$3" "$2"; CL_MODEL="$m" cstamp "$3" "$s"; [ $r = 0 ] && gresult "$3" "$2"; }
cl() { local s CL_ROOT=${CL_ROOT:-}; s=$(date -u +%FT%T); [ -z "$CL_ROOT" ] && [ -s "$1/root.txt" ] && grep -qs "Records beyond this folder" "$1/PROMPT.md" && CL_ROOT=$(cat "$1/root.txt"); slot; (cd "$1" && FORCE_PROMPT_CACHING_5M=1 $LOW "$CLAUDE" -p "Read PROMPT.md and follow it. Read only files in this folder${CL_ROOT:+ and the records under $CL_ROOT that PROMPT.md allows}." \
  ${CL_ROOT:+--add-dir "$CL_ROOT"} \
  --model "${CL_MODEL:-opus}" --effort medium --max-budget-usd "${CL_BUDGET:-5}" $RO < /dev/null > "$3.stream"); local r=$?; sfin claude "$3.stream" "$3" "$2"; cstamp "$3" "$s"; [ $r = 0 ] && cresult "$3" "$2"; }
KITSH="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/kit.sh"
# review_run <id>: the blind reviewers of process/review/<id>/ (scripts/review.py starts it), then the merge: Codex astra medium (cx),
# Claude Fable medium (cl, reads the project root; budget 10 USD), Gemini Neon medium (gm, role review) when it has a seat. Every seat ends
# by 20 min (a hung seat never blocks the next round).
review_run() { local D=process/review/$1 m ran=" " k g pg wd; [ -d "$D" ] || return 1; export CL_ROOT=$PWD
  export CL_MODEL=fable CL_BUDGET=10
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
