#!/usr/bin/env python3
"""Rewrite HISTORY.md from the records (no model call, no judgment): the readable history of the project that every
session can open, continuing the engine-era pages in archive/engine/.

  python scripts/history.py [--root .]

Also writes experiments/index.md (one line per experiment; missing estimands flagged).
Reads: experiments/*/ (prereg.md title / estimand / Code change, prereg.lock, report.md status, verdict.json,
audit.md or audit.json, jobs.jsonl or results/jobs.jsonl), knowledge/outcomes.jsonl, knowledge/claims.jsonl,
knowledge/graveyard.jsonl, scouts/*/, decisions.jsonl. Writes HISTORY.md (overwritten each time).
Run it after every closed decision and at the hourly check.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path


def jl(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if isinstance(r, dict):
                out.append(r)
    return out


def jload(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except ValueError:
        return {}


def cell(s, n: int = 120) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).replace("|", "/").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def field(text: str, name: str) -> str:
    m = re.search(rf"^- {re.escape(name)}:\s*(.+)$", text, re.M)
    return re.sub(r"\s+#.*$", "", m.group(1)).strip() if m else ""


def estimand(pre: str) -> str:
    """`- Estimand:`; an engine-era prereg has none: its `- Question:` line, else its predictions' metrics, marked."""
    e = field(pre, "Estimand")
    if e:
        return e
    q = field(pre, "Question")
    if q:
        return f"(question) {q}"
    ms = list(dict.fromkeys(re.findall(r"^\s*-?\s*metric:\s*(\S+)", pre, re.M)))
    return f"(metrics) {', '.join(ms)}" if ms else ""


def _num(d: Path) -> int:
    m = re.fullmatch(r"E-(\d+)", d.name)
    return int(m.group(1)) if m else -1


def experiment(ed: Path) -> dict:
    pre = (ed / "prereg.md").read_text(encoding="utf-8", errors="replace") if (ed / "prereg.md").exists() else ""
    title = next(iter(re.findall(r"^#\s*(.+)$", pre, re.M)), "")
    rep = (ed / "report.md").read_text(encoding="utf-8", errors="replace") if (ed / "report.md").exists() else ""
    m = re.search(r"^status:\s*(\w+)", rep, re.M)
    v = jload(ed / "verdict.json")
    audit = ""
    audits = sorted(ed.glob("audit_*.md"), key=lambda f: int(re.sub(r"\D", "", f.stem) or 0)) or \
        ([ed / "audit.md"] if (ed / "audit.md").exists() else [])
    if audits:
        a = audits[-1].read_text(encoding="utf-8", errors="replace")
        mp = re.findall(r"^pass:\s*(\w+)", a, re.M)
        mv = re.findall(r"^verdict:\s*(\w+)", a, re.M)
        audit = ("pass" if mp and mp[-1].lower() == "true" else "fail" if mp else "?") + (f" ({mv[-1]})" if mv else "")
    elif (ed / "audit.json").exists():
        audit = "pass" if jload(ed / "audit.json").get("pass") is True else "fail"
    last: dict = {}
    for j in jl(ed / "results" / "jobs.jsonl") + jl(ed / "jobs.jsonl"):  # engine-era rows, then kit lines; last wins
        rid = j.get("run_id") or j.get("name")
        if rid:
            last[rid] = {**last.get(rid, {}), **j}
    jobs = list(last.values())

    def gh(j):
        try:
            if j.get("gpu_h") is not None:
                return float(j["gpu_h"])
            return float(j.get("gpus") or 0) * (float(j["end"]) - float(j["start"])) / 3600
        except (KeyError, TypeError, ValueError):
            return 0.0
    gpu_h = sum(gh(j) for j in jobs)
    running = sum(1 for j in jobs if j.get("status") in ("running", "launched"))
    legacy = jload(ed / "closed.json")
    reviewed = bool(list(ed.glob("review*.md")))
    return {"id": ed.name, "title": title, "reviewed": reviewed, "estimand": estimand(pre), "code": field(pre, "Code change"),
            "legacy_outcome": legacy.get("outcome", ""),
            "locked": (ed / "prereg.lock").exists(), "status": m.group(1) if m else "", "verdict": v.get("verdict", ""),
            "audit": audit, "gpu_h": gpu_h, "jobs": len(jobs), "running": running}


def render(root: Path) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    exps = [experiment(d) for d in sorted((root / "experiments").glob("E-*"), key=_num) if d.is_dir() and re.fullmatch(r"E-\d+", d.name)]
    outcomes = jl(root / "knowledge" / "outcomes.jsonl")
    closed = {e["id"]: {"exp": e["id"], "outcome": e["legacy_outcome"]} for e in exps if e["legacy_outcome"]}
    closed.update({o.get("exp"): o for o in outcomes})
    claims = jl(root / "knowledge" / "claims.jsonl")
    grave = jl(root / "knowledge" / "graveyard.jsonl")
    decisions = [d for d in jl(root / "decisions.jsonl") if d.get("status", "open") == "open"]
    by = {}
    for o in closed.values():
        by[o.get("outcome") or "?"] = by.get(o.get("outcome") or "?", 0) + 1
    L = [f"# {root.name} — history", "",
         f"Updated {now} by `scripts/history.py` from the records (no model call). Current state: [RESEARCH.md](RESEARCH.md). "
         + ("Engine-era history (before session mode): [archive/engine/HISTORY.md](archive/engine/HISTORY.md)."
            if (root / "archive" / "engine" / "HISTORY.md").exists() else ""),
         "",
         f"Experiments {len(exps)} · closed {len(closed)} ({', '.join(f'{k} {v}' for k, v in sorted(by.items())) or 'none'})"
         f" · running jobs {sum(e['running'] for e in exps)} · measured GPU-h {sum(e['gpu_h'] for e in exps):.1f}"
         f" · claims {len(claims)} · graveyard {len(grave)} · open decisions {len(decisions)}", ""]

    L += ["## Decisions (newest first)", "", "| Date | Experiment | Outcome | Computed / auditor | Note |", "|---|---|---|---|---|"]
    for o in reversed(outcomes[-200:]):
        L.append(f"| {cell(o.get('t'), 16)} | [{o.get('exp')}](experiments/{o.get('exp')}/) | **{cell(o.get('outcome'), 12)}** "
                 f"| {cell(o.get('computed_verdict') or o.get('verdict'), 10)} / {cell(o.get('auditor_verdict') or o.get('audit_verdict'), 10)}"
                 + (" (override)" if o.get("override") else "") + f" | {cell(o.get('note'), 160)} |")
    if not outcomes:
        L.append("| | | | | (none yet) |")

    th = root / "process" / "theses.md"
    heads = re.findall(r"^## (T-\d+.*)$", th.read_text(encoding="utf-8", errors="replace"), re.M) if th.exists() else []
    L += ["", "## Theses (process/theses.md)", ""] + ([f"- {h}" for h in heads] or ["(none yet: the next scout batch proposes them)"])
    L += ["", "## Experiments in flight", "", "| ID | Title | Estimand | Code | Review | Lock | Report | Verdict (computed) | Audit | Jobs |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    live = [e for e in exps if e["id"] not in closed]
    for e in reversed(live[-60:]):
        L.append(f"| [{e['id']}](experiments/{e['id']}/) | {cell(e['title'], 70)} | {cell(e['estimand'], 60)} | {e['code']} "
                 f"| {'✓' if e['reviewed'] else '–'} | {'✓' if e['locked'] else '–'} | {e['status'] or '–'} | {e['verdict'] or '–'} | {e['audit'] or '–'} "
                 f"| {e['jobs']}" + (f" ({e['running']} running)" if e["running"] else "") + " |")
    if not live:
        L.append("| | (none) | | | | | | | | |")

    tested = {ev.get("ref") for c in claims for ev in (c.get("evidence") or []) if isinstance(ev, dict)}
    untested = [c for c in claims if c.get("kind") in ("hypothesis", "solution", "problem", "question")
                and c.get("status") in ("open", "hypothesized", "observed", "parked")
                and not any(isinstance(ev, dict) and ev.get("type") == "experiment" for ev in (c.get("evidence") or []))]
    L += ["", "## Idea board: earlier ideas not tested yet (taking one up = a candidate for the value gate)", "",
          "| Claim | Kind | Status | Gate class | Title |", "|---|---|---|---|---|"]
    if len(untested) > 80:
        L.append(f"| | | | | ({len(untested) - 80} older ones not shown: knowledge/claims.jsonl) |")
    for c in reversed(untested[-80:]):
        L.append(f"| {c.get('id')} | {c.get('kind')} | {c.get('status')} | {c.get('value_class') or 'not gated'} | {cell(c.get('title') or c.get('statement'), 110)} |")
    if not untested:
        L.append("| | | | | (none) |")
    revive = [g for g in grave if g.get("revive_if")]
    if revive:
        L += ["", "Graveyard entries with a revive condition (check whether it is now met): "
              + "; ".join(f"{g.get('id')} ({cell(g.get('revive_if'), 80)})" for g in revive[-20:])]

    L += ["", "## Claims", ""]
    order = ["supported", "refuted", "hypothesized", "observed", "open", "parked", "killed"]
    groups: dict = {}
    for c in claims:
        groups.setdefault(c.get("status", "open"), []).append(c)
    for s in order + sorted(set(groups) - set(order)):
        if groups.get(s):
            L.append(f"**{s}** ({len(groups[s])}): " + "; ".join(
                f"{c.get('id')} {cell(c.get('title') or c.get('statement'), 70)}" for c in groups[s][-25:]))
            L.append("")

    scouts = sorted((root / "scouts").glob("*/")) if (root / "scouts").is_dir() else []
    if scouts:
        adopted: dict = {}
        for c in claims:
            m = re.match(r"(scouts/[^ ]+)", str(c.get("gate") or ""))
            if m:
                adopted.setdefault(m.group(1).rstrip("/").split("/")[-1], []).append(c)
        L += ["## Scout batches and the value gate", "",
              "| Batch (seats) | Codex | Claude | Gate (PASS / MERGE / PARK / REJECT) | Classes | Adopted |", "|---|---|---|---|---|---|"]
        tot = {"cand": 0, "pass": 0, "adopt": 0, "split": 0}
        for b in reversed(scouts[-30:]):
            cnt = []
            for who in ("codex", "claude"):
                f = b / f"{who}.md"
                t = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
                n = len(re.findall(r"^- title:", t, re.M)) if f.exists() else None
                st = re.findall(r"source_type:\s*\"?(bridge|lit-lit|lit-open|obs-only)", t)
                st = " (" + ", ".join(f"{x} {st.count(x)}" for x in ("bridge", "lit-lit", "lit-open", "obs-only") if st.count(x)) + ")" if st else ""
                cnt.append(f"[{n} gaps]({b.relative_to(root).as_posix()}/{who}.md){st}" if n is not None else "–")
            gv, gc = [], []
            gates = sorted(b.glob("gate_*.md")) or ([b / "gate.md"] if (b / "gate.md").exists() else [])
            per: dict = {}
            for g in gates:
                t = g.read_text(encoding="utf-8", errors="replace")
                rows = re.findall(r"id:\s*\"?(K\d+)\"?.*?verdict:\s*\"?(PASS|MERGE|PARK|REJECT).*?class:\s*\"?(strong|moderate|incremental|superficial)", t)
                v = [r[1] for r in rows]
                k = [r[2] for r in rows]
                who = g.stem.replace("gate_", "").replace("gate", "gate")
                per[who] = {r[0]: r[2] in ("strong", "moderate") for r in rows}
                gv.append(f"[{who}]({g.relative_to(root).as_posix()}): " + " / ".join(str(v.count(x)) for x in ("PASS", "MERGE", "PARK", "REJECT")))
                gc.append(f"{who}: " + ", ".join(f"{x} {k.count(x)}" for x in ("strong", "moderate", "incremental", "superficial") if k.count(x)))
                tot["cand"] += len(v); tot["pass"] += v.count("PASS")
            if len(per) == 2:
                a, b2 = per.values()
                split = sum(1 for key in set(a) & set(b2) if a[key] != b2[key])
                tot["split"] += split
                gc.append(f"split {split}")
            gv, gc = "<br>".join(gv) or "–", "; ".join(gc)
            ad = adopted.get(b.name, [])
            tot["adopt"] += len(ad)
            roles = (b / "roles.txt").read_text(encoding="utf-8").strip() if (b / "roles.txt").exists() else ""
            L.append(f"| {b.name}{' (' + roles + ')' if roles else ''} | {cnt[0]} | {cnt[1]} | {gv} | {gc or '–'} | "
                     + (", ".join(str(c.get("id")) for c in ad) or "0") + " |")
        L += ["", f"Last 30 batches: {tot['cand']} gate verdicts, {tot['pass']} PASS, {tot['split']} candidates the two gates split on, {tot['adopt']} adopted.", ""]
        cls = [c.get("value_class") for c in claims if c.get("value_class")]
        if cls:
            L += ["Adopted claims by gate class: " + ", ".join(f"{x} {cls.count(x)}" for x in
                  ("strong", "moderate", "incremental", "superficial") if cls.count(x)), ""]

    L += ["## All experiments", "", "| ID | Title | Outcome | Verdict | Audit | GPU-h |", "|---|---|---|---|---|---|"]
    for e in reversed(exps):
        L.append(f"| [{e['id']}](experiments/{e['id']}/) | {cell(e['title'], 80)} | {cell((closed.get(e['id']) or {}).get('outcome'), 10) or '–'} "
                 f"| {e['verdict'] or '–'} | {e['audit'] or '–'} | {e['gpu_h']:.2f} |")
    if grave:
        L += ["", "## Graveyard (newest first)", ""]
        L += [f"- {g.get('id', '')} {cell(g.get('summary'), 100)} — {cell(g.get('reason'), 120)}" for g in reversed(grave[-50:])]
    return "\n".join(L) + "\n"


def index(root: Path) -> str:
    """experiments/index.md: one line per experiment, for the scouts and the reviewer to deduplicate against."""
    exps = [experiment(d) for d in sorted((root / "experiments").glob("E-*"), key=_num) if d.is_dir() and re.fullmatch(r"E-\d+", d.name)]
    out = {o.get("exp"): o.get("outcome") for o in jl(root / "knowledge" / "outcomes.jsonl")}
    L = ["# Experiments (generated by scripts/history.py; one line each: id · outcome · title · estimand)", ""]
    for e in exps:
        oc = out.get(e["id"]) or e["legacy_outcome"] or (f"verdict {e['verdict']} (not closed)" if e["verdict"] else "") \
            or ("running" if e["running"] else e["status"] or "-")
        L.append(f"- {e['id']} · {oc} · {cell(e['title'], 100)} · "
                 + (cell(e["estimand"], 120) if e["estimand"] else "ESTIMAND MISSING"))
    return "\n".join(L) + "\n"


def claims_index(root: Path) -> str:
    """knowledge/claims_index.md: one line per claim and graveyard entry, the value gate's duplicate check (the gate
    reads this instead of the whole knowledge folder: 12-09, qtopics gates read ~650k tokens each)."""
    L = ["# Claims and graveyard (generated by scripts/history.py; id · status · thesis · estimand / question)", ""]
    for c in jl(root / "knowledge" / "claims.jsonl"):
        q = c.get("estimand") or c.get("root_question") or c.get("text") or c.get("claim") or ""
        L.append(f"- {c.get('id', '?')} · {c.get('status', '')} · {c.get('thesis', '')} · {cell(str(q), 160)}")
    for g in jl(root / "knowledge" / "graveyard.jsonl"):
        q = g.get("idea") or g.get("question") or g.get("text") or g.get("reason") or ""
        L.append(f"- {g.get('id', '?')} · graveyard · {cell(str(q), 140)} · revive_if: {cell(str(g.get('revive_if', '')), 80)}")
    return "\n".join(L) + "\n"


def spend(root: Path, hours: float = 24) -> str:
    """Model spend of the calls whose receipts changed in the last `hours`: Claude $ (receipts' total_cost_usd) and
    Codex tokens (turn.completed usage), by role. The PI session's own spend is not in any receipt."""
    import time
    cut, claude, codex = time.time() - hours * 3600, {}, {}
    files = list(root.glob("experiments/*/calls/**/*.json*")) + list(root.glob("scouts/**/*.json*"))
    for f in files:
        try:
            if f.stat().st_mtime < cut or f.stat().st_size > 200_000_000:
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        n = f.name
        role = ("scout" if "scouts" in f.parts and "gate" not in n else "gate" if "gate" in n else
                "review" if "review" in str(f) else "audit" if "audit" in str(f) else
                "executor" if "exec" in n else "other")
        usd, tok = 0.0, 0
        for ln in text.splitlines() if n.endswith(".jsonl") else [text]:
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if isinstance(x, dict) and x.get("type") == "result" and x.get("total_cost_usd"):
                usd = max(usd, float(x["total_cost_usd"]))         # a stream may repeat the final result
            if isinstance(x, dict) and x.get("type") == "turn.completed":
                u = x.get("usage") or {}
                tok += int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0))
        if usd:
            claude[role] = claude.get(role, 0) + usd
        if tok:
            codex[role] = codex.get(role, 0) + tok
    c = ", ".join(f"{k} ${v:.1f}" for k, v in sorted(claude.items(), key=lambda kv: -kv[1])) or "none"
    x = ", ".join(f"{k} {v / 1e6:.1f}M" for k, v in sorted(codex.items(), key=lambda kv: -kv[1])) or "none"
    return (f"spend, last {hours:.0f} h: Claude ${sum(claude.values()):.1f} ({c}); Codex "
            f"{sum(codex.values()) / 1e6:.1f}M tokens ({x})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    (root / "HISTORY.md").write_text(render(root), encoding="utf-8")
    if (root / "experiments").is_dir():
        (root / "experiments" / "index.md").write_text(index(root), encoding="utf-8")
    if (root / "knowledge").is_dir():
        (root / "knowledge" / "claims_index.md").write_text(claims_index(root), encoding="utf-8")
    print(f"HISTORY.md, experiments/index.md and knowledge/claims_index.md written ({root})")
    print(spend(root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
