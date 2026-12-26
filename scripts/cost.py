#!/usr/bin/env python3
"""Model spend of a project, measured from what the tools already write. No model call, no judgment.

  python3 scripts/cost.py [--root .] [--hours 24] [--log]     one project: the regular check line (--log appends it
                                                              to process/spend.jsonl, so a kit change can be compared)
  python3 scripts/cost.py --all [--hours 24]                  every project registered on this machine, and the total

What it counts:
- Claude calls (`claude -p` receipts anywhere under the root: experiments, scouts, process, knowledge): their
  total_cost_usd, by role (scout, gate, review, audit, executor, other:<folder>).
- The PI session: Claude Code's own transcripts (~/.claude/projects/<session folder>/**/*.jsonl), priced from each
  message's usage with PRICE (API list prices, $ per 1M tokens; cache writes 1 h unless the usage splits them).
  Before 12-12 this was not counted at all, though it was ~41% of Claude spend in the 12-10 audit.
- Codex calls (`codex exec --json` receipts): tokens split into fresh input, cached input and output, by role. Codex
  runs on a subscription, not per token: what limits it is the plan's window, so the line also shows the account's
  window use (% of the window, from the newest ~/.codex/sessions record), when it resets, its rise per hour since the
  last logged line, and the share of fresh tokens per role (fresh input and output are what fill the window).
- Per result (7 days): Claude $ (calls + PI) per claim adopted and per experiment closed, when those rows carry a date.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

# $ per 1M tokens: input, output, cache read, cache write 5 min, cache write 1 h (Anthropic list prices, 2026-11)
PRICE = {
    "fable": (8.0, 40.0, 0.20, 10.0, 16.0),
    "opus": (4.0, 20.0, 0.20, 5.0, 8.0),
    "sonnet": (2.0, 10.0, 0.10, 2.5, 4.0),
    "haiku": (0.10, 0.50, 0.01, 0.125, 0.20),
}
SKIP_DIRS = {".git", "data", "code", "results", "node_modules", "archive", "reference", "__pycache__", "figures"}
WAKE = Path(os.environ.get("KIT_WAKE_DIR", Path.home() / ".cache" / "rloop" / "wake"))


def role_of(rel: Path) -> str:
    p, n = str(rel), rel.name
    if rel.parts[0] == "scouts":
        return "gate" if "gate" in p else "repair" if "repair" in p else "scout"
    if "review" in p or "fixcheck" in p or "launch" in p:
        return "review"
    if "audit" in p:
        return "audit"
    if "exec" in n or "/exec" in p:
        return "executor"
    return f"other:{rel.parts[0]}"


def receipts(root: Path, cut: float, sids: set | None = None):
    """Yield (role, claude $, codex (fresh, cached, output)) per receipt changed after cut; collect the Claude
    session ids of the receipts into sids (their transcripts are not the PI's). A `claude -p --resume` call reports
    the session's running total, so a session's receipts count by increments (12-14: a repair thread of six receipts
    summed to $9.47 against $2.30 spent)."""
    by_sid = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in fns:
            if not fn.endswith((".json", ".jsonl")):
                continue
            f = Path(dp) / fn
            try:
                st = f.stat()
                t = st.st_mtime
                rel = f.relative_to(root).parts
                m = re.match(r"(\d{6})-(\d{4})", rel[1]) if len(rel) > 2 and rel[0] == "scouts" else None
                if m:                          # a batch's name is its start: survives a copy that resets mtimes
                    try:
                        t = min(t, dt.datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M").timestamp())
                    except ValueError:
                        pass
                if t < cut or st.st_size > 200_000_000:
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if '"total_cost_usd"' not in text and '"turn.completed"' not in text:
                continue
            # The call's own time wins over the file's: a move or copy resets every mtime (12-18: a project move made
            # 24 h read $771 against ~$38 spent). A receipt with no time of its own is counted apart, as untimed.
            ts = [dt.datetime.fromisoformat(x).replace(tzinfo=dt.timezone.utc).timestamp() for x in
                  re.findall(r'"timestamp":\s*"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)', text)]
            ts += [int(x, 16) / 1000 for x in                     # a Codex thread id is a UUIDv7: its start time
                   re.findall(r'"thread_id":\s*"([0-9a-f]{8})-([0-9a-f]{4})-7', text) for x in [x[0] + x[1]]]
            untimed = not ts and not m
            if ts:
                t = max(ts)
                if t < cut:
                    continue
            usd, fresh, cached, out = 0.0, 0, 0, 0
            found = re.findall(r'"session_id":\s*"([0-9a-f-]{36})"', text) if '"total_cost_usd"' in text else []
            if sids is not None:
                sids.update(found)
            for ln in text.splitlines() if fn.endswith(".jsonl") else [text]:
                try:
                    x = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(x, dict):
                    continue
                if x.get("type") == "result" and x.get("total_cost_usd"):
                    usd = max(usd, float(x["total_cost_usd"]))     # a stream may repeat the final result
                if x.get("type") == "turn.completed":
                    u = x.get("usage") or {}
                    i, c = int(u.get("input_tokens", 0)), int(u.get("cached_input_tokens", 0))
                    fresh, cached, out = fresh + i - c, cached + c, out + int(u.get("output_tokens", 0))
            role = role_of(f.relative_to(root)) + (" (untimed)" if untimed else "")
            if usd and found:
                by_sid.setdefault(found[-1], []).append((usd, role))
                usd = 0.0
            if usd or fresh or cached or out:
                yield role, usd, (fresh, cached, out)
    for runs in by_sid.values():
        prev = 0.0
        for usd, role in sorted(runs):
            yield role, usd - prev, (0, 0, 0)
            prev = usd


def family(model: str) -> str:
    return next((k for k in PRICE if k in (model or "")), "opus")


def price(model: str, u: dict) -> float:
    pi, po, pr, w5, w1 = PRICE[family(model)]
    cc = u.get("cache_creation") or {}
    w5t, w1t = cc.get("ephemeral_5m_input_tokens"), cc.get("ephemeral_1h_input_tokens")
    if w5t is None and w1t is None:
        w5t, w1t = 0, u.get("cache_creation_input_tokens", 0)
    return (u.get("input_tokens", 0) * pi + u.get("output_tokens", 0) * po + u.get("cache_read_input_tokens", 0) * pr
            + (w5t or 0) * w5 + (w1t or 0) * w1) / 1e6


def session_dirs(root: Path) -> list[Path]:
    """Claude Code transcript folders of the sessions opened at the root or at a folder registered for it."""
    cwds = {str(root), str(root.parent)}   # a PI session may be opened at the parent folder
    f = WAKE / "roots.txt"
    for ln in (f.read_text().splitlines() if f.exists() else []):
        r, _, c = ln.partition("\t")
        if r == str(root) and c:
            cwds.add(c)
    base = Path.home() / ".claude" / "projects"
    return [base / re.sub(r"[^A-Za-z0-9]", "-", c) for c in sorted(cwds)]


def kit_call(text: str) -> bool:
    """True when a transcript's first user message is a kit call's ("Read ...PROMPT.md and follow it")."""
    for ln in text.splitlines():
        if '"user"' in ln:
            try:
                x = json.loads(ln)
                c = x["message"]["content"] if x.get("type") == "user" else None
            except (ValueError, KeyError, TypeError):
                continue
            if c is not None:
                c = c if isinstance(c, str) else " ".join(str(b.get("text", "")) for b in c if isinstance(b, dict))
                return bool(re.match(r"\s*Read \S*PROMPT\.md and follow it", c))
    return False


def pi_spend(root: Path, cut: float, skip: set = frozenset()) -> float:
    """$ of the interactive (PI) sessions' own messages after cut; each message id counted once. `claude -p` calls
    started at the root write their transcripts into the same folder: the sessions in skip (ids from the receipts)
    are left out, as receipts count them (12-14: rloop's "PI" was 42% executor calls counted twice); so is a kit call that
    still runs, whose receipt holds no session id yet (12-19: running Sonnet executors read as a PI that mixed models)."""
    seen, usd = set(), 0.0
    for d in session_dirs(root):
        for f in glob.glob(str(d / "**" / "*.jsonl"), recursive=True):
            try:
                if os.path.getmtime(f) < cut:
                    continue
                text = open(f, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            if kit_call(text):
                continue
            for ln in text.splitlines():
                if '"usage"' not in ln:
                    continue
                try:
                    x = json.loads(ln)
                    m = x.get("message") or {}
                    ts = dt.datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")).timestamp()
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                mid = m.get("id") or x.get("uuid")
                if ts < cut or mid in seen or not isinstance(m.get("usage"), dict) or x.get("sessionId") in skip:
                    continue
                seen.add(mid)
                usd += price(m.get("model", ""), m["usage"])
    return usd


def codex_window():
    """(used %, window minutes, resets_at epoch) of the Codex account, from the newest session record, or None."""
    fs = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/*/*/*/*.jsonl")), key=os.path.getmtime)
    for f in reversed(fs[-5:]):
        try:
            t = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        m = list(re.finditer(r'"primary":\{"used_percent":([\d.]+),"window_minutes":(\d+),"resets_at":(\d+)', t))
        if m:
            g = m[-1]
            return float(g.group(1)), int(g.group(2)), int(g.group(3))
    return None


# Codex API list prices, $ per 1M tokens: input, cached input, output (third-party listings 2026-12; Codex itself runs
# on the plan window, so this only puts Codex next to Claude's $ in one unit)
CODEX_PRICE = {"astra": (8.0, 0.40, 40.0), "sol": (2.0, 0.10, 10.0)}


def codex_usage(hours: float = 24, root: Path | None = None) -> str:
    """One line for the regular check: the window (used %, its rise per hour over the last 6 h from the session records,
    when it fills vs when it resets), and the last `hours` of Codex use by model on this account (fresh input + output
    tokens, API-equivalent $), with this project's share when root is given. Reads ~/.codex/sessions only."""
    cut, now = time.time() - hours * 3600, time.time()
    use, pts, mine = {}, [], 0.0
    for f in glob.glob(os.path.expanduser("~/.codex/sessions/*/*/*/*.jsonl")):
        try:
            if os.path.getmtime(f) < min(cut, now - 6 * 3600):
                continue
            lines = open(f, encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        model, cwd, tot = "", "", None
        for ln in lines:
            if '"turn_context"' in ln or '"session_meta"' in ln:
                try:
                    pl = json.loads(ln).get("payload") or {}
                except ValueError:
                    continue
                model, cwd = pl.get("model") or model, cwd or pl.get("cwd") or ""
            elif '"token_count"' in ln:
                try:
                    x = json.loads(ln)
                    ts = dt.datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")).timestamp()
                except (ValueError, KeyError):
                    continue
                pl = x.get("payload") or {}
                pr = (pl.get("rate_limits") or {}).get("primary") or {}
                if pr.get("used_percent") is not None:
                    pts.append((ts, float(pr["used_percent"]), pr.get("resets_at")))
                if ts >= cut and (pl.get("info") or {}).get("total_token_usage"):
                    tot = pl["info"]["total_token_usage"]
        if not tot or os.path.getmtime(f) < cut:
            continue
        fam = "astra" if "astra" in model else "sol" if "sol" in model else model or "?"
        fi, ca, ou = tot.get("input_tokens", 0) - tot.get("cached_input_tokens", 0), tot.get("cached_input_tokens", 0), tot.get("output_tokens", 0)
        pr_ = CODEX_PRICE.get(fam, (0, 0, 0))
        usd = (fi * pr_[0] + ca * pr_[1] + ou * pr_[2]) / 1e6
        u = use.setdefault(fam, [0, 0.0])
        u[0] += fi + ou
        u[1] += usd
        if root and cwd.startswith(str(root)):
            mine += usd
    pts.sort()
    w = codex_window()
    s = "Codex: "
    if w:
        s += f"window {w[0]:.0f}% of {w[1] / 1440:.0f} d, resets {dt.datetime.fromtimestamp(w[2]).strftime('%m-%d %H:%M')}"
        rec = [p for p in pts if p[0] >= now - 6 * 3600 and p[2] == w[2]]
        if len(rec) >= 2 and rec[-1][0] - rec[0][0] > 1800:
            r = (rec[-1][1] - rec[0][1]) / ((rec[-1][0] - rec[0][0]) / 3600)
            s += f", {r:+.1f}%/h over the last {(rec[-1][0] - rec[0][0]) / 3600:.0f} h"
            if r > 0:
                full = now + (100 - w[0]) / r * 3600
                s += f", full ~{dt.datetime.fromtimestamp(full).strftime('%m-%d %H:%M')}"
    else:
        s += "window unknown"
    s += " (information only: never ration Codex for it)"
    tot_usd = sum(u[1] for u in use.values())
    s += f"; last {hours:.0f} h: " + (", ".join(f"{k} {v[0] / 1e6:.1f}M tok ${v[1]:.0f}" for k, v in sorted(use.items()))
                                     or "no calls") + f" (API-equivalent ${tot_usd:.0f}"
    s += (f", this project ${mine:.0f})" if root else ")")
    return s


def dated(path: Path, cut: float) -> int:
    n = 0
    for ln in (path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []):
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        d = next((x.get(k) for k in ("date", "created", "closed", "t") if isinstance(x.get(k), str)), "")
        try:
            if dt.datetime.fromisoformat(d[:19]).timestamp() >= cut:
                n += 1
        except ValueError:
            continue
    return n


def _parse_iso_ts(val) -> float | None:
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        d = dt.datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def gemini_receipts(root: Path, cut: float) -> dict:
    """Aggregate Antigravity CLI (`agy`) / Gemini JSON receipts (`gemini*.json`, and the answer.json of a review seat or an idea author) under root changed after cut."""
    out = {"calls": 0, "fresh": 0, "cached": 0, "output": 0, "thinking": 0}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in fns:
            if not (fn.endswith(".json") and (fn.startswith("gemini") or fn == "answer.json")):
                continue
            f = Path(dp) / fn
            try:
                st = f.stat()
                if st.st_mtime < cut or st.st_size > 10_000_000:
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if '"response"' not in text or '"usage"' not in text or (fn == "answer.json" and '"kit_model": "gemini' not in text) or '"total_cost_usd"' in text:
                continue
            objs = []
            try:
                x = json.loads(text)
                if isinstance(x, dict):
                    objs.append(x)
            except ValueError:
                for ln in text.splitlines():
                    try:
                        x = json.loads(ln)
                        if isinstance(x, dict) and "response" in x and isinstance(x.get("usage"), dict):
                            objs.append(x)
                    except ValueError:
                        continue
            for obj in objs:
                if not isinstance(obj.get("usage"), dict):
                    continue
                ts = _parse_iso_ts(obj.get("timestamp"))
                if ts is not None and ts < cut:
                    continue
                u = obj["usage"]
                try:
                    inp = int(u.get("input_tokens") or 0)
                    ca = int(u.get("cache_read_tokens") or u.get("cached_input_tokens") or 0)
                    ot = int(u.get("output_tokens") or 0)
                    th = int(u.get("thinking_tokens") or 0)
                except (TypeError, ValueError):
                    continue
                if not (inp or ca or ot or th):
                    continue
                out["calls"] += 1
                out["fresh"] += inp                    # agy: input_tokens leaves cache reads out, output_tokens holds the thinking
                out["cached"] += ca                    # (total_tokens = input + output, 12-20)
                out["output"] += max(0, ot - th)
                out["thinking"] += th
    return out


def gemini_today(root: Path | None = None) -> tuple[int, int]:
    """(this project calls today, all projects calls today) from ~/.cache/rloop/gemini_usage_YYYYMMDD.json."""
    p = Path(os.environ.get("KIT_GEMINI_USAGE_DIR") or Path.home() / ".cache" / "rloop") / f"gemini_usage_{dt.date.today().strftime('%Y%m%d')}.json"
    try:
        u = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(u, dict):
            return 0, 0
    except (OSError, ValueError):
        return 0, 0
    is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)
    tot = sum(v for v in u.values() if is_int(v))
    raw_mine = u.get(os.path.realpath(str(root)), 0) if root else 0
    mine = raw_mine if is_int(raw_mine) else 0
    return mine, tot


def measure(root: Path, hours: float) -> dict:
    cut = time.time() - hours * 3600
    claude, fresh, cached, out, sids = {}, {}, 0, 0, set()
    for role, usd, (fr, ca, ou) in receipts(root, cut, sids):
        if usd:
            claude[role] = claude.get(role, 0) + usd
        if fr or ou:
            fresh[role] = fresh.get(role, 0) + fr + ou
        cached += ca
    return {"t": dt.datetime.now().isoformat(timespec="minutes"), "hours": hours,
            "claude_usd": {k: round(v, 2) for k, v in claude.items()}, "pi_usd": round(pi_spend(root, cut, sids), 2),
            "codex_fresh": fresh, "codex_cached": cached, "gemini": gemini_receipts(root, cut)}


def line(m: dict, root: Path | None = None) -> str:
    calls = sum(m["claude_usd"].values())
    c = ", ".join(f"{k} ${v:.1f}" for k, v in sorted(m["claude_usd"].items(), key=lambda kv: -kv[1])) or "none"
    tot = sum(m["codex_fresh"].values()) or 1
    x = ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in sorted(m["codex_fresh"].items(), key=lambda kv: -kv[1])) or "none"
    s = (f"spend, last {m['hours']:.0f} h: Claude ${calls + m['pi_usd']:.1f} (PI session ${m['pi_usd']:.1f}; calls: {c}); "
         f"Codex {sum(m['codex_fresh'].values()) / 1e6:.1f}M fresh + {m['codex_cached'] / 1e6:.1f}M cached tokens (fresh by role: {x})")
    gm = m.get("gemini") or {}
    g_mine, g_tot = gemini_today(root)
    if gm.get("calls") or g_mine:
        s += (f"; Gemini (agy): {gm.get('calls', 0)} calls, {gm.get('fresh', 0) / 1e3:.1f}k fresh + "
              f"{gm.get('cached', 0) / 1e3:.1f}k cached + {(gm.get('output', 0) + gm.get('thinking', 0)) / 1e3:.1f}k out/think"
              f" (today {g_mine}/{g_tot})")
    w = codex_window()
    if w:
        rate = ""
        prev = last_logged(root) if root else None
        if prev and prev.get("codex_window_pct") is not None:
            h = (time.time() - dt.datetime.fromisoformat(prev["t"]).timestamp()) / 3600
            if h > 0.2 and w[0] >= prev["codex_window_pct"]:
                r = (w[0] - prev["codex_window_pct"]) / h
                left = (100 - w[0]) / r if r > 0 else None
                rate = f", +{r:.1f}%/h" + (f", full in {left:.0f} h" if left else "")
        m["codex_window_pct"] = w[0]
        s += (f"; Codex window {w[0]:.0f}% of {w[1] / 1440:.0f} d{rate}, resets "
              f"{dt.datetime.fromtimestamp(w[2]).strftime('%m-%d %H:%M')}")
    if root:
        cut = time.time() - 7 * 86400
        a, e = dated(root / "knowledge" / "claims.jsonl", cut), dated(root / "knowledge" / "outcomes.jsonl", cut)
        dcs = dated(root / "decisions.jsonl", cut)
        if a or e or dcs:
            wk = measure(root, 24 * 7) if m["hours"] != 24 * 7 else m
            usd = sum(wk["claude_usd"].values()) + wk["pi_usd"]
            s += (f"; 7 d: Claude ${usd:.0f}" + (f", ${usd / a:.0f} per claim adopted ({a})" if a else "")
                  + (f", ${usd / e:.0f} per experiment closed ({e})" if e else "")
                  + (f", ${usd / dcs:.1f} per decision recorded ({dcs})" if dcs else ""))
        cy = cycles(root)
        if cy is not None:
            wk = measure(root, 24 * 7) if m["hours"] != 24 * 7 else m
            usd = sum(wk["claude_usd"].values()) + wk["pi_usd"]
            s += (f"; cycles completed (Now): {cy}" + (f", ${usd / cy:.0f} per cycle (7 d spend)" if cy else
                                                      f", none for ${usd:.0f} spent in 7 d"))
    return s


def cycles(root: Path):
    """Completed theory -> design -> test -> theory cycles, summed over the Goal status lines of RESEARCH.md Now;
    None when Now does not say."""
    try:
        now = (root / "RESEARCH.md").read_text(errors="replace").split("## Now", 1)[1].split("\n## ", 1)[0]
    except (OSError, IndexError):
        return None
    ns = re.findall(r"cycles completed[^:\n]*:\s*(\d+)", now, re.I)
    return sum(int(n) for n in ns) if ns else None


def last_logged(root: Path):
    f = root / "process" / "spend.jsonl"
    try:
        return json.loads(f.read_text().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None


def roots() -> list[Path]:
    f = WAKE / "roots.txt"
    out = []
    for ln in (f.read_text().splitlines() if f.exists() else []):
        r = Path(ln.partition("\t")[0])
        if (r / "CHARTER.md").exists() and r not in out:
            out.append(r)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    if a.all:
        tot = 0.0
        for r in roots():
            m = measure(r, a.hours)
            usd = sum(m["claude_usd"].values()) + m["pi_usd"]
            tot += usd
            print(f"{r}: Claude ${usd:.1f} (PI ${m['pi_usd']:.1f}); Codex {sum(m['codex_fresh'].values()) / 1e6:.1f}M fresh")
        w = codex_window()
        print(f"all: Claude ${tot:.1f} in {a.hours:.0f} h" + (f"; Codex window {w[0]:.0f}%" if w else ""))
        return 0
    root = Path(a.root).resolve()
    m = measure(root, a.hours)
    print(line(m, root))
    if a.log:
        (root / "process").mkdir(exist_ok=True)
        with open(root / "process" / "spend.jsonl", "a") as fh:
            fh.write(json.dumps(m) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
