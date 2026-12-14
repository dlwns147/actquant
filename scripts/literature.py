#!/usr/bin/env python3
"""The project's literature records (knowledge/literature/): no decisions, only filing and slicing.

  python scripts/literature.py add <answer.md> --batch scouts/<batch> --by codex
      files the answer's ```searches block: searches -> searches.jsonl (appended), refs -> refs.jsonl (upserted by id),
      papers -> map.jsonl (upserted by id; fields id, title, date, result, assumption, endpoint, open, contradicts).
  python scripts/literature.py slice --areas "kv cache; moe routing" --out <packet>/literature.md [--max 40]
      writes the map rows that mention any area term (newest first) and the earlier searches on them; prints the row
      count and the newest paper month, so the PI can see whether an area is thin or stale.
"""
import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LIT = ROOT / "knowledge" / "literature"


def load(p: Path) -> list:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def save(p: Path, rows: list) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def block(text: str) -> dict:
    """The ```searches blocks; a ```yaml / ```yml block counts too when it has a searches / refs / papers key (readers
    sometimes fence it that way: issue 261207-2136)."""
    data: dict = {}
    for tag, b in re.findall(r"```(searches|yaml|yml)[ \t]*\n(.*?)```", text, re.S):
        try:
            v = yaml.safe_load(b) or {}
        except yaml.YAMLError as e:
            if tag == "searches":
                sys.exit(f"searches block does not parse: {e}")
            continue
        if not isinstance(v, dict) or (tag != "searches" and not any(k in v for k in ("searches", "refs", "papers"))):
            continue
        for k in ("searches", "refs", "papers"):
            data.setdefault(k, []).extend(v.get(k) or [])
    return data


def month(r: dict) -> str:
    d = str(r.get("date") or "")
    if re.match(r"\d{4}-\d{2}", d):
        return d[:7]
    m = re.match(r"arXiv:(\d{2})(\d{2})\.", str(r.get("id", "")))
    return f"20{m.group(1)}-{m.group(2)}" if m else ""


def add(a) -> None:
    import fcntl
    LIT.mkdir(parents=True, exist_ok=True)
    with open(LIT / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        _add(a)


def _add(a) -> None:
    text = Path(a.answer).read_text(encoding="utf-8", errors="replace")
    data = block(text)
    if not any(data.get(k) for k in ("searches", "refs", "papers")):
        sys.exit(f"{a.answer}: no searches / refs / papers block found ({text.count(chr(96) * 3) // 2} fenced blocks): "
                 "nothing filed")
    today = dt.date.today().isoformat()
    s = load(LIT / "searches.jsonl")
    for q in data.get("searches", []):
        s.append({"query": q.get("query"), "where": q.get("where"), "found": q.get("hits") or [],
                  "conclusion": q.get("open"), "date": today, "batch": a.batch, "by": a.by})
    save(LIT / "searches.jsonl", s)
    refs = {r.get("id"): r for r in load(LIT / "refs.jsonl")}
    for r in data.get("refs", []):
        if r.get("id"):
            refs[r["id"]] = {**refs.get(r["id"], {}), "id": r["id"], "title": r.get("title"), "url": r.get("url"),
                             "verified": True, "checked_at": r.get("checked") or today, "batch": a.batch, "scout": a.by}
    save(LIT / "refs.jsonl", list(refs.values()))
    mp = {r.get("id"): r for r in load(LIT / "map.jsonl")}
    keys = ("id", "title", "date", "result", "assumption", "endpoint", "open", "contradicts")
    for r in data.get("papers", []):
        if r.get("id"):
            mp[r["id"]] = {**mp.get(r["id"], {}), **{k: r.get(k) for k in keys if r.get(k)},
                           "added": mp.get(r["id"], {}).get("added") or today, "batch": a.batch, "by": a.by}
    save(LIT / "map.jsonl", list(mp.values()))
    print(f"searches +{len(data.get('searches', []))}, refs {len(data.get('refs', []))}, papers {len(data.get('papers', []))}"
          f" -> map {len(mp)} rows")


STOP = {"with", "from", "that", "this", "after", "before", "into", "over", "under", "between", "which", "their",
        "models", "model", "method", "methods", "based", "using", "via", "versus", "against", "when", "where"}


def slice_(a) -> None:
    terms = [t.strip().lower() for t in re.split(r"[;,]", a.areas) if t.strip()]
    # a short key matches as a phrase; a descriptive phrase (> 3 words) matches when half of its content words do
    # (12-14 subset: phrase-length areas matched 2 rows of 165 relevant)
    words = {t: [w for w in re.findall(r"[a-z0-9][a-z0-9+.-]{2,}", t) if w not in STOP] for t in terms}

    def hit(r) -> bool:
        s = json.dumps(r, ensure_ascii=False).lower()
        for t in terms:
            if t in s:
                return True
            w = words[t]
            if len(t.split()) > 3 and w and sum(x in s for x in w) * 2 >= len(w):
                return True
        return False
    rows = sorted((r for r in load(LIT / "map.jsonl") if hit(r)), key=month, reverse=True)
    qs = [q for q in load(LIT / "searches.jsonl") if hit({"q": q.get("query")})][-a.max:]
    L = [f"# Literature map: {a.areas}", "", f"{len(rows)} papers (newest {month(rows[0]) if rows else 'none'}); "
         f"showing {min(len(rows), a.max)}. Ids listed here need not be searched again.", ""]
    for r in rows[: a.max]:
        L.append(f"- {r.get('id')} ({month(r)}) {r.get('title', '')}")
        for k in ("result", "assumption", "endpoint", "open", "contradicts"):
            if r.get(k):
                L.append(f"  - {k}: {r[k]}")
    L += ["", "## Searches already made", ""] + [f"- {q.get('query')} -> {q.get('conclusion') or ''}" for q in qs]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{a.areas}: {len(rows)} papers, newest {month(rows[0]) if rows else 'none'}, {len(qs)} searches -> {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add"); p.add_argument("answer"); p.add_argument("--batch", required=True); p.add_argument("--by", required=True)
    p = sub.add_parser("slice"); p.add_argument("--areas", required=True); p.add_argument("--out", required=True)
    p.add_argument("--max", type=int, default=40)
    a = ap.parse_args()
    add(a) if a.cmd == "add" else slice_(a)


if __name__ == "__main__":
    main()
