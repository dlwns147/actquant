#!/bin/bash
# User-level SessionStart hook, installed once per machine by `python3 scripts/install_hook.py` (no per-project
# install). On startup / resume / compact it finds the project the session is in and runs the kit's newest
# hooks/session-start.sh on it:
#   - cwd is a project root (CHARTER.md + hooks/session-start.sh)            -> its Resume;
#   - exactly one project root up to 3 folders below cwd (a parent folder)   -> its Resume and its CLAUDE.md;
#   - several below                                                            -> one line naming them;
#   - a `.kit-root` file in the session folder (one line: the root, absolute or relative) -> that root.
# Never upward (a packet folder inside a project must stay blind), never in `claude -p` calls (reviewers, checks,
# idea authors load user settings too), never when KIT_NO_HOOK is set, and not where the folder's own settings already
# install session-start.sh (no double output).
# `--part K` (K = 2..PARTS of session-start.sh, one more hook command each, since Claude Code limits the output of one command, not of all): prints part K of what
# part 1 of this same start made and left in the cache; it looks for no project and makes nothing. Where there is no Resume, part 1 says so (`none`).
[ -n "$KIT_NO_HOOK" ] && exit 0
PART=1; [ "$1" = --part ] && PART=$2
p=$PPID
for _ in 1 2 3 4 5 6; do
  [ -z "$p" ] || [ "$p" -le 1 ] && break
  a=$(ps -o args= -p "$p" 2>/dev/null)
  exe=${a%% *}; exe=${exe##*/}                    # the claude binary itself, not a shell whose text names it
  [ "$exe" = claude ] && { case " $a " in *" -p "*|*" --print "*) exit 0;; esac; break; }
  p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
done
in=$(cat 2>/dev/null); export KIT_HOOK_IN="${in:- }"
parts() { python3 - "$1" "${KIT_WAKE_DIR:-$HOME/.cache/rloop/wake}/resume" <<'PY'
import hashlib, json, os, sys, time
part, d, t0 = sys.argv[1], sys.argv[2], time.time()
try:
    s = json.loads(os.environ["KIT_HOOK_IN"])
    f = os.path.join(d, hashlib.sha256(f"{s['session_id']} {s.get('source')}".encode()).hexdigest()[:20])
except (ValueError, KeyError, TypeError):
    sys.exit()
if part == "none":
    os.makedirs(d, exist_ok=True)
    open(f, "w").write("[]")
    sys.exit()
while time.time() - t0 < 26:
    try:
        if os.stat(f).st_mtime > t0 - 10:             # not the one of an earlier start of this session
            p = json.load(open(f))
            print(p[int(part) - 1] if int(part) <= len(p) else "", end="")
            sys.exit()
    except (OSError, ValueError):
        pass
    time.sleep(0.2)
if part == "2":
    print("# Resume: the parts after the first were not ready in time; if no part 1 is above, or a part is missing: `bash hooks/session-start.sh . --all` at the project root")
PY
}
[ "$PART" -gt 1 ] && { parts "$PART"; exit 0; }
cwd=$(printf '%s' "$in" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("cwd",""))' 2>/dev/null)
src=$(printf '%s' "$in" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("source","?"))' 2>/dev/null)
cwd=${cwd:-$PWD}
# The folder the session was opened at, not the one its commands have moved to: Claude Code loads settings (and so a project's own start hook) from
# the first only (12-24: a session opened beside its project and working in it got no Resume at a compaction, this hook left it to settings nobody had loaded).
at=${CLAUDE_PROJECT_DIR:-$cwd}
[ -f "$at/.kit-root" ] || [ -f "$at/CHARTER.md" ] && cwd=$at
T0=$(date +%s.%N)
# the folder's own settings already run a session-start.sh that exists here (an old path from another machine does not count)
for f in "$at/.claude/settings.json" "$at/.claude/settings.local.json"; do
  for h in $(grep -hso '[^" ]*hooks/session-start\.sh' "$f" | sed "s#^\\\$CLAUDE_PROJECT_DIR#$at#; s#^\\\${CLAUDE_PROJECT_DIR}#$at#"); do
    [ -f "$h" ] || h="$at/$h"; [ -f "$h" ] || continue
    grep -q KIT_HOOK_IN "$h" || parts none 2>/dev/null       # a copy from before the parts prints one text
    exit 0
  done
done
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # the template clone's hook is always the newest one
maint() {                                          # machine settings (idempotent), run after the Resume is printed
  [ -n "${KIT_SSH_DIR:-$HOME/.ssh}" ] && python3 "$KIT/../scripts/install_hook.py" --ssh-only --quiet \
    --ssh-dir "${KIT_SSH_DIR:-$HOME/.ssh}" >/dev/null 2>&1   # reuse ssh connections
  [ -z "$KIT_WAKE_DIR" ] && python3 "$KIT/../scripts/install_hook.py" --no-push-only >/dev/null 2>&1   # push notifications off (user)
  [ -z "$KIT_WAKE_DIR" ] && python3 "$KIT/../scripts/install_hook.py" --cron-only >/dev/null 2>&1   # cron wake line
  [ -z "$KIT_WAKE_DIR" ] && python3 "$KIT/../scripts/install_hook.py" --guard-only >/dev/null 2>&1  # launch guard (PreToolUse)
}
resume() {                                         # print the Resume, log the run (12-17: 3 of 4 projects showed no Resume
  # after most compactions; the log says whether the hook ran, when, for what and how much it printed)
  out=$(bash "$KIT/session-start.sh" "$@"); printf '%s\n' "$out"
  d=${KIT_WAKE_DIR:-$HOME/.cache/rloop/wake}; mkdir -p "$d" 2>/dev/null
  printf '%s\t%s\t%s\t%s\t%s bytes\t%.1f s\n' "$(date '+%F %T')" "$src" "$1" "$cwd" "${#out}" \
    "$(echo "$(date +%s.%N) - $T0" | bc 2>/dev/null || echo 0)" >> "$d/hook.log" 2>/dev/null
  ( maint ) </dev/null >/dev/null 2>&1 &
  exit 0
}
reg() {                                            # register for scripts/wake.py (the hourly check from cron)
  d=${KIT_WAKE_DIR:-$HOME/.cache/rloop/wake}; mkdir -p "$d" 2>/dev/null &&
    { grep -vxF "$(printf '%s\t%s' "$1" "$cwd")" "$d/roots.txt" 2>/dev/null; printf '%s\t%s\n' "$1" "$cwd"; } > "$d/roots.tmp" &&
    mv "$d/roots.tmp" "$d/roots.txt"
}
if [ -f "$cwd/.kit-root" ]; then                   # a pointer: the project root is elsewhere (e.g. a sibling folder)
  r=$(head -1 "$cwd/.kit-root" | tr -d '\r'); case "$r" in /*) ;; *) r="$cwd/$r";; esac
  r=$(cd "$r" 2>/dev/null && pwd)
  [ -n "$r" ] && [ -f "$r/CHARTER.md" ] && { reg "$r"; resume "$r" --with-rules; }
  parts none 2>/dev/null
  echo "# .kit-root in $cwd does not name a project root (a folder with CHARTER.md)"; ( maint ) </dev/null >/dev/null 2>&1 & exit 0
fi
if [ -f "$cwd/CHARTER.md" ] && [ -f "$cwd/hooks/session-start.sh" ]; then
  reg "$cwd"; resume "$cwd"
fi
roots=$(timeout 4 find "$cwd" -maxdepth 4 \( -name '.*' -o -name node_modules -o -name archive -o -name reference \
  -o -name experiments -o -name data -o -name results -o -name scouts -o -name knowledge \) -prune \
  -o -path '*/hooks/session-start.sh' -print 2>/dev/null | sed 's#/hooks/session-start.sh$##' |
  while read -r r; do [ -f "$r/CHARTER.md" ] && echo "$r"; done)
n=$(printf '%s' "$roots" | grep -c .)
if [ "$n" = 1 ]; then
  reg "$roots"; resume "$roots" --with-rules
elif [ "$n" -gt 1 ]; then
  # one live root among stale copies (12-14: qtopics' session folder also held an old engine copy, so the session got
  # no Resume and was never registered for the cron wake): the only root whose RESEARCH.md changed in the last 2 days
  live=$(printf '%s\n' "$roots" | while read -r r; do [ -n "$(find "$r/RESEARCH.md" -mmin -2880 2>/dev/null)" ] && echo "$r"; done)
  if [ "$(printf '%s' "$live" | grep -c .)" = 1 ]; then
    echo "# Several project roots below; the live one (RESEARCH.md changed in 2 days) is $live (pin it with a .kit-root file here)"
    reg "$live"; resume "$live" --with-rules
  fi
  echo "# Research projects below this folder (open the one you work on, or run its hooks/session-start.sh):"
  printf '%s\n' "$roots" | head -10 | sed 's/^/- /'
fi
parts none 2>/dev/null
( maint ) </dev/null >/dev/null 2>&1 &
exit 0
