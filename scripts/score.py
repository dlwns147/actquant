#!/usr/bin/env python3
"""Reference scorer: the verdict of one experiment from its locked prereg rows and results/per_unit.jsonl.

  python scripts/score.py experiments/E-0012 [--out verdict.json] [--boot 2000]

No judgment: it applies the prereg's `predictions` rows as written.
- prereg.md has a ```predictions block (YAML list). Rows with `role: win | kill` decide; each has `metric`, `group`,
  `direction: above | below`, a numeric `threshold`, and optionally `vs: <rival group>` (the value is then the mean
  difference group - rival; `relative: true` divides it by the rival mean).
- results/per_unit.jsonl: one line per unit and arm: {"metric", "group", "unit", "value"} (+ "split", + "by").
  With `split` present, only `"split": "eval"` lines count. `"by": {"task": .., "model": .., ...}` names the unit's
  level of each factor the design varies; every row is then also reported per level (`checks[i].by`), so no result
  is read from the average alone (no decision is made from the breakdown).
- verdict: promote = every win row met and no kill row met; kill = a kill row met; hold = anything else, or fewer
  scored units than the prereg's `- Units per arm: N` in an arm a row uses; invalid = promote / kill from inputs with
  `problems` (malformed rows, duplicate / non-finite units, a unit in two splits, a missing or wrong prereg.lock).
- Paired by unit when both arms have the same units; otherwise the two means, each arm resampled on its own.
- For each row: value, n per arm, and a bootstrap 95% interval of the value (paired by unit when both arms share
  unit ids), so the PI and the auditor see whether the margin is inside the noise.
- A registered composite rule (several intervals combined by the prereg's analyzer) is one row with `rule: true` and
  `analyzer: <path in the experiment folder>`, scored from per-group 0/1 rows (`unit: rule`): it is exempt from the
  per-unit interval and units-per-arm checks (the analyzer holds the per-unit data; the audit recomputes it), but the
  analyzer file must exist (issue 261218-0857-project-7da2).
- The prereg's sha256 is printed with the result; compare it with prereg.lock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

import yaml


def rows_of(prereg: str) -> list[dict]:
    blocks = re.findall(r"```predictions\s*\n(.*?)```", prereg, re.S)
    for b in reversed(blocks):
        try:
            v = yaml.safe_load(b)
        except yaml.YAMLError:
            continue
        v = v.get("predictions") if isinstance(v, dict) else v
        if isinstance(v, list):
            return [r for r in v if isinstance(r, dict) and r.get("metric")]
    return []


def strata(path: Path) -> dict:
    """{factor: {level: set of units}} from the `by` fields of results/per_unit.jsonl (eval split when splits exist)."""
    out: dict = {}
    if not path.exists():
        return out
    lines = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            lines.append(json.loads(ln)) if ln.strip() else None
        except ValueError:
            pass
    has_split = any("split" in r for r in lines)
    for r in lines:
        if has_split and r.get("split") != "eval" or not isinstance(r.get("by"), dict):
            continue
        for k, v in r["by"].items():
            out.setdefault(str(k), {}).setdefault(str(v), set()).add(str(r.get("unit")))
    return out


def units(path: Path, problems: list | None = None) -> dict:
    """{metric: {group: {unit: value}}} (eval split only when splits are given). Duplicate (metric, group, unit) lines,
    non-numeric or non-finite values and units in two splits are reported in `problems`."""
    import math
    out: dict = {}
    problems = problems if problems is not None else []
    if not path.exists():
        problems.append(f"{path} does not exist")
        return out
    lines = []
    for n, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if ln.strip():
            try:
                lines.append(json.loads(ln))
            except ValueError:
                problems.append(f"line {n} of {path.name} is not JSON")
    has_split = any("split" in r for r in lines)
    split_of: dict = {}
    for i, r in enumerate(lines):
        if "unit" not in r:
            problems.append(f"line {i + 1} has no unit id")
        key = (str(r.get("metric")), str(r.get("group")), str(r.get("unit", i)))
        if has_split:
            sp = split_of.setdefault(str(r.get("unit", i)), set())
            sp.add(r.get("split"))
            if r.get("split") != "eval":
                continue
        try:
            v = float(r["value"])
            if not math.isfinite(v):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            problems.append(f"no finite value for {key}")
            continue
        grp = out.setdefault(key[0], {}).setdefault(key[1], {})
        if key[2] in grp:
            problems.append(f"duplicate unit {key}")
            continue
        grp[key[2]] = v
    leaked = sorted(u for u, sp in split_of.items() if len(sp - {None}) > 1)
    if leaked:
        problems.append(f"{len(leaked)} unit(s) in more than one split, e.g. {leaked[:3]}")
    return out


def _ran_on(ln: str):
    try:
        return str(json.loads(ln).get("ran_on"))
    except (ValueError, AttributeError):
        return None


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def value(row: dict, data: dict, pick=None) -> float | None:
    """The row's value: the group mean, or with `vs` the difference to the rival (paired by unit when both arms have
    the same units, else the difference of the two means). `pick(arm_units) -> list of units` resamples (bootstrap)."""
    gs = data.get(str(row.get("metric")), {})
    a = gs.get(str(row.get("group")), {})
    if not a:
        return None
    pick = pick or (lambda keys, arm=None: list(keys))
    vs = row.get("vs")
    if not vs:
        return _mean([a[u] for u in pick(sorted(a))])
    b = gs.get(str(vs), {})
    if not b:
        return None
    if set(a) == set(b):  # paired
        ks = pick(sorted(a))
        ma, mb = _mean([a[u] for u in ks]), _mean([b[u] for u in ks])
    else:  # unpaired: each arm on its own units
        ma, mb = _mean([a[u] for u in pick(sorted(a), "a")]), _mean([b[u] for u in pick(sorted(b), "b")])
    if ma is None or mb is None:
        return None
    d = ma - mb
    if row.get("relative"):
        return d / abs(mb) if mb else None
    return d


def interval(row: dict, data: dict, boot: int, rng: random.Random) -> list | None:
    if not boot or value(row, data) is None:
        return None
    gs = data.get(str(row.get("metric")), {})
    if any(len(gs.get(str(g), {})) < 2 for g in filter(None, (row.get("group"), row.get("vs")))):
        return None                     # fewer than 2 independent units: no interval (12-09: n=1 gave [v, v])
    vals = []
    for _ in range(boot):
        v = value(row, data, lambda keys, arm=None: [rng.choice(keys) for _ in keys])
        if v is not None:
            vals.append(v)
    if len(vals) < 2:
        return None
    vals.sort()
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]


def breakdown(row: dict, data: dict, keep: set, boot: int, rng: random.Random) -> dict:
    """The row's value, n per arm and interval on the units of one level of a factor."""
    sub = {m: {g: {u: v for u, v in us.items() if u in keep} for g, us in gs.items()} for m, gs in data.items()}
    gs = sub.get(str(row.get("metric")), {})
    return {"value": value(row, sub), "ci95": interval(row, sub, boot, rng),
            "n": {g: len(gs.get(str(g), {})) for g in filter(None, (row.get("group"), row.get("vs")))}}


def score(ed: Path, boot: int = 2000, seed: int = 0, results: str = "results") -> dict:
    pre = (ed / "prereg.md").read_text(encoding="utf-8")
    problems: list = []
    data = units(ed / results / "per_unit.jsonl", problems)
    by = strata(ed / results / "per_unit.jsonl")
    rng = random.Random(seed)
    t = re.search(r"^- Runs on:[ \t]*([^(\n]*)", pre, re.M)   # the full target up to "(" (12-14 qtopics: first word only)
    want = t.group(1).strip().rstrip(".;,").strip() if t else ""
    if want and want.lower() not in ("any", "none"):
        f = ed / results / "per_unit.jsonl"
        bad = [n for n, ln in enumerate(f.read_text(encoding="utf-8").splitlines() if f.exists() else [], 1)
               if ln.strip() and (_ran_on(ln) or "").strip().lower() != want.lower()]
        if bad:
            problems.append(f"{len(bad)} row(s) not recorded as run on {want} (`ran_on`), e.g. line {bad[0]}")
    m = re.search(r"^- Units per arm:\s*([\d,]+)", pre, re.M)
    need = int(m.group(1).replace(",", "")) if m else 0
    rows = rows_of(pre)
    if not rows:
        problems.append("no ```predictions block with rows in prereg.md")
    checks, short, notes = [], {}, []
    for r in rows:
        role = str(r.get("role", "")).lower()
        if role not in ("win", "kill"):
            continue
        d = str(r.get("direction", "")).lower()
        try:
            thr = float(r.get("threshold"))
        except (TypeError, ValueError):
            thr = None
        if d not in ("above", "below") or thr is None or not r.get("group"):
            problems.append(f"the {role} row on {r.get('metric')} needs group, direction above | below and a numeric threshold")
        v = value(r, data)
        above = d == "above"
        status = "no data" if v is None else "invalid row" if thr is None or d not in ("above", "below") else \
            ("met" if (v > thr if above else v < thr) else "not met")
        gs = data.get(str(r.get("metric")), {})
        n = {g: len(gs.get(str(g), {})) for g in filter(None, (r.get("group"), r.get("vs")))}
        rule = r.get("rule") is True
        if rule and not (r.get("analyzer") and (ed / str(r.get("analyzer"))).is_file()):
            problems.append(f"the rule row on {r.get('metric')} needs `analyzer: <file in the experiment folder>` "
                            "that computes it from the per-unit data")
        for g, k in ({} if rule else n).items():
            if need and k < need:
                short[f"{r.get('metric')}/{g}"] = k
            if results == "results" and 0 < k < 2:
                problems.append(f"{r.get('metric')}/{g} has {k} unit in the full run: one aggregate row gives no "
                                f"interval; register and write per-unit rows")
            vals = set(gs.get(str(g), {}).values())
            if k >= 2 and len(vals) == 1:
                notes.append(f"{r.get('metric')}/{g}: all {k} units have the same value ({next(iter(vals))}); "
                             f"check that the metric is per unit")
        checks.append({"role": role, "metric": r.get("metric"), "group": r.get("group"), "vs": r.get("vs"),
                       "direction": d, "threshold": thr, "value": v, "status": status, "n": n,
                       "paired": bool(r.get("vs")) and set(gs.get(str(r.get("group")), {})) == set(gs.get(str(r.get("vs")), {})),
                       "ci95": interval(r, data, boot, rng),
                       "by": {f: {lv: breakdown(r, data, us, boot, rng) for lv, us in sorted(lvs.items())}
                              for f, lvs in by.items()}})
    win = [c for c in checks if c["role"] == "win"]
    kill = [c for c in checks if c["role"] == "kill"]
    for w in win:  # a value that would meet a win row and a kill row on the same quantity
        for k in kill:
            if (w["metric"], w["group"], w["vs"]) == (k["metric"], k["group"], k["vs"]) and None not in (w["threshold"], k["threshold"]):
                lo_w, hi_w = (w["threshold"], float("inf")) if w["direction"] == "above" else (float("-inf"), w["threshold"])
                lo_k, hi_k = (k["threshold"], float("inf")) if k["direction"] == "above" else (float("-inf"), k["threshold"])
                if max(lo_w, lo_k) < min(hi_w, hi_k):
                    problems.append(f"win and kill rows on {w['metric']} of {w['group']} overlap")
    if re.search(r"^- Pairing:\s*paired", pre, re.M | re.I):
        for c in checks:
            if c["vs"] and not c["paired"]:
                problems.append(f"the prereg says paired but {c['group']} and {c['vs']} have different units")
    if not win and not kill:
        verdict = "none"
    elif any(c["status"] == "met" for c in kill):
        verdict = "kill"
    elif win and all(c["status"] == "met" for c in win) and all(c["status"] == "not met" for c in kill):
        verdict = "promote"
    else:
        verdict = "hold"
    if short and verdict != "hold":
        verdict = "hold"
    sha = hashlib.sha256((ed / "prereg.md").read_bytes()).hexdigest()
    lock = ed / "prereg.lock"
    lock_ok = lock.exists() and lock.read_text(encoding="utf-8").split()[:1] == [sha]
    if not lock_ok:
        problems.append("prereg.lock missing or not the sha256 of prereg.md")
    if problems and verdict in ("promote", "kill"):
        verdict = "invalid"  # never a decisive verdict from inputs with problems
    return {"verdict": verdict, "problems": problems, "notes": notes, "units_short": short, "units_required": need,
            "checks": checks, "prereg_sha256": sha, "lock_ok": lock_ok, "source": f"{results}/per_unit.jsonl"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="the experiment folder (with prereg.md and results/per_unit.jsonl)")
    ap.add_argument("--out", default=None, help="also write the result here (e.g. experiments/E-0012/verdict.json)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--results", default="results", help="the results folder inside the experiment (smoke: results/smoke)")
    a = ap.parse_args(argv)
    res = score(Path(a.experiment), a.boot, results=a.results)
    s = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(s + "\n", encoding="utf-8")
    print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
