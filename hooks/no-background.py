#!/usr/bin/env python3
"""PreToolUse hook for executor calls (`ex` in scripts/kit.sh passes it with --settings). An executor runs as ONE
non-interactive turn: nothing re-invokes it, so a Bash call with run_in_background (or a Monitor / wakeup tool)
would leave a poller whose result nobody reads. Refuse it and say what to do instead."""
import json
import sys

try:
    d = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
t, i = d.get("tool_name", ""), d.get("tool_input") or {}
if (t == "Bash" and i.get("run_in_background")) or t in ("Monitor", "ScheduleWakeup", "CronCreate"):
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny",
        "permissionDecisionReason":
            "You run as one non-interactive turn; nothing re-invokes you, so a background task or monitor is never "
            "read. Wait in the foreground (a sleep loop, each command <= 10 min) for a smoke that ends within ~20 min; "
            "otherwise detach the job (rules 4-6), set report.md status smoke_pending / running with its run id, "
            "and end. A helper that must outlive you starts only with `bg` (rule 12b)."}}))
sys.exit(0)
