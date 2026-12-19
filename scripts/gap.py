#!/usr/bin/env python3
"""The packets and the verdict table of one gap search (PROCESS.md "Step 1: Gap search"; run by scripts/gap_search.sh). Decides nothing: the gates do.

  gap.py new "<topic>" "<the user's words>" | "<plan id> S<k>"    makes scouts/<id>/ with areas.md; prints the folder
  gap.py readers <dir>      packets of the two frontier readers for the topic
  gap.py frontier <dir>     frontier.md of this search from their answers (one is enough)
  gap.py gates <dir>        packets of the two value gates
  gap.py apply <dir>        round 1: the table of "Apply the gate verdicts"; packets of the repairs, prints `K<n> <author seat>` for each
  gap.py regate <dir>       the revised candidates for the two gates; prints none when nothing goes back
  gap.py result <dir>       result.md: per candidate, is the question open | does the answer hold | what follows
"""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidates import block  # noqa: E402

VALUE, ORDER = ("strong", "moderate"), ("PASS", "MERGE", "PARK", "REJECT")


def die(m: str):
    raise SystemExit(f"gap.py: {m}")


def directives(role: str, to: Path) -> None:
    to.write_text(subprocess.run([sys.executable, "scripts/directives.py", role], capture_output=True, text=True).stdout)


def new(topic: str, words: str) -> int:
    said = " ".join(words.split())
    step = said if re.match(r"[\w.-]+ S\d+$", said) else f'user: "{said}"'
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:24].strip("-") or "topic"
    b0 = Path("scouts") / f"{dt.datetime.now():%y%m%d-%H%M}-gap-{slug}"
    b, n = b0, 2
    while b.exists():
        b, n = Path(f"{b0}-{n}"), n + 1
    b.mkdir(parents=True)
    (b / "areas.md").write_text(
        f"# Scope of this search\n- Plan step: {step}\n- Topic: {topic}\n- Families: not listed; the methods that work best are in process/frontier.md\n"
        "- The topic and the user's words set the scope; where they go beyond the charter's goals, they widen it. Its limits (cost, models, machines) hold.\n")
    r = subprocess.run([sys.executable, "scripts/plan.py", "check", "scout", str(b / "areas.md")], capture_output=True, text=True)
    if r.returncode:
        (b / "areas.md").unlink()
        b.rmdir()
        die(r.stderr.strip() or "the plan step was refused")
    (b / "request.txt").write_text(words + "\n")
    (b / "topic.txt").write_text(" ".join(topic.split()) + "\n")
    print(b)
    return 0


def readers(b: Path) -> int:
    for m in ("codex", "claude"):
        p = b / f"reader_{m}"
        (p / "process").mkdir(parents=True, exist_ok=True)
        (p / "templates").mkdir(exist_ok=True)
        shutil.copy("CHARTER.md", p)
        shutil.copy("templates/frontier.md", p / "templates")
        if Path("process/frontier.md").exists():
            shutil.copy("process/frontier.md", p / "process")
        directives("scout", p / "directives.md")
        (p / "PROMPT.md").write_text(Path("prompts/literature_reader.md").read_text() + f"""
Mode: frontier. The only goal of this map is the topic below, whatever goals CHARTER.md lists (it gives the limits: cost, models, machines):
  {(b / 'topic.txt').read_text().strip()}
Give at least 10 papers in the searches block, among them those that disagree with each other, those that report a failure without explaining it, and those whose
explanation is assumed and not tested: the next step starts from them.
""")
    return 0


def frontier(b: Path) -> int:
    out = []
    for m in ("codex", "claude"):
        f = b / f"reader_{m}.md"
        x = re.findall(r"```frontier\s*\n(.*?)\n```", f.read_text(errors="replace"), re.S) if f.exists() else []
        if x:
            out.append(f"# Map of reader {len(out) + 1} (blind to the other; where the two disagree, check the passage)\n" + re.sub(r"(?m)^Refreshed:", "Read:", x[-1]))
    if not out:
        die("no reader returned a ```frontier block")
    (b / "frontier.md").write_text(f"Refreshed: {dt.date.today()}\n\n" + "\n\n".join(out) + "\n")
    return 0


def sections(f: Path) -> dict:
    """{K1: its `## K1` section} up to the next one or the answer's closing blocks."""
    if not f.exists():
        return {}
    return {m.group(1): m.group(0).rstrip() + "\n"
            for m in re.finditer(r"(?ms)^## (K\d+)\b.*?(?=^## K\d+\b|^```(?:repair|searches)|\Z)", f.read_text(errors="replace"))}


def gates(b: Path) -> int:
    for f in ("knowledge/graveyard.jsonl", "knowledge/outcomes.jsonl"):
        Path(f).parent.mkdir(exist_ok=True)
        Path(f).touch()
    Path("knowledge/literature").mkdir(exist_ok=True)
    files = [f for f in ("CHARTER.md", "process/frontier.md", "HISTORY.md", "process/theses.md", "knowledge/claims_index.md", "experiments/index.md",
                         "knowledge/graveyard.jsonl", "knowledge/outcomes.jsonl", "knowledge/literature") if Path(f).exists()]
    for g in ("codex", "claude"):
        p = b / f"gate_{g}"
        subprocess.run([sys.executable, "scripts/packet.py", str(p), *files], check=True, stdout=subprocess.DEVNULL)
        (p / "process").mkdir(exist_ok=True)
        for a, z in ((b / "frontier.md", p / "process/frontier.md"), (b / "areas.md", p / "areas.md"), (b / "candidates.md", p / "candidates.md"),
                     (Path("prompts/value_gate.md"), p / "PROMPT.md")):
            z.unlink(missing_ok=True)                     # this search's map, not the project's; never written through a link
            shutil.copy(a, z)
        directives("gate", p / "directives.md")
    return 0


def rows(f: Path) -> dict:
    y = block(f.read_text(errors="replace"), "gate") if f.exists() else None
    return {str(r.get("id")): r for r in (y or {}).get("gate") or [] if isinstance(r, dict)}


def settled(x: dict) -> bool:
    return str(x.get("repair") or "").strip().lower().startswith("settled")


def answered(x: dict) -> bool:
    """Settled because a source answers it; `settled (unresolvable)` retires the test, not the question."""
    return settled(x) and not re.match(r"settled\s*\(?\s*(unresolvable|infeasible|bound|cannot)", str(x["repair"]).strip(), re.I)


def rule(c: dict, l: dict, math: bool = False) -> str:
    """The first row of PROCESS.md "Apply the gate verdicts" that matches."""
    if settled(c) or settled(l):
        return "settled" if answered(c) or answered(l) else "not adopted (no permitted test can resolve it)"
    val = [str(x.get("class", "")).lower() in VALUE for x in (c, l)]
    ver = [str(x.get("verdict", "")).upper() for x in (c, l)]
    if all(val) and math:
        return "derivation"
    if all(val):
        if "REJECT" not in ver and all(v in ORDER for v in ver):
            return "adopt " + max(ver, key=ORDER.index)
        if all(str(x.get("design") or "").strip() for x, v in zip((c, l), ver) if v not in ORDER[:3]):
            return "first test"
        return "repair"
    return "split" if any(val) else "repair"


def both(b: Path, name: str) -> dict:
    c, l = rows(b / f"{name}_codex.md"), rows(b / f"{name}_claude.md")
    return {k: (c.get(k), l.get(k)) for k in set(c) | set(l)}


def is_math(section: str) -> bool:
    return bool(re.search(r"(?mi)^- deliverable:\W*math", section))


def leads(b: Path) -> list:
    """What the scouts left under `leads:` in their last answers: questions nobody judged."""
    out = []
    for m in ("codex", "claude", "gemini"):
        t = (b / f"{m}.md").read_text(errors="replace") if (b / f"{m}.md").exists() else ""
        for x in re.findall(r"(?ms)^\W*leads:\W*?[ \t]*(.*?)(?=^```|^\w+:|^#|\Z)", t):
            x = x.strip()
            if len(x) > 20 and not re.match(r"(none|\[\])", x, re.I):
                out.append(f"### {m}\n{x}")
    return out


def objections(k: str, g: tuple, names: tuple) -> str:
    return "\n".join(f"## {k}, gate {i}\n" + "\n".join(f"- {n}: {x.get(n)}" for n in names if x.get(n)) for i, x in enumerate(g, 1)) + "\n"


WHY = ("reason", "nearest", "shown", "repair", "missing", "design")


def keys(b: Path) -> dict:
    f = b / "keys.md"
    return dict(re.findall(r"(?m)^(K\d+) = (.*)$", f.read_text())) if f.exists() else {}


def apply(b: Path) -> int:
    cand, src, g, st = sections(b / "candidates.md"), keys(b), both(b, "gate"), {}
    for k in cand:
        c, l = g.get(k) or (None, None)
        if not c or not l:
            die(f"{k} has no row from {'the Codex' if not c else 'the Claude'} gate")
        st[k] = rule(c, l, is_math(cand[k]))
    for k, s in st.items():
        if s not in ("repair", "split"):
            continue
        p = b / f"repair_{k}"
        p.mkdir(exist_ok=True)
        (p / "objections.md").write_text(objections(k, g[k], ("verdict", "class") + WHY))
        # the second round stays blind to the other gate's verdict; only a value split passes its class and citation
        (p / "objections_gates.md").write_text(objections(k, g[k], ("class",) + WHY if s == "split" else WHY))
        (p / "candidate.md").write_text(cand[k])
        if s == "repair":
            (p / "process").mkdir(exist_ok=True)
            shutil.copy("prompts/scout_repair.md", p / "PROMPT.md")
            for a, z in (("prompts/gap.md", p), ("CHARTER.md", p), (b / "areas.md", p), (b / "frontier.md", p / "process")):
                shutil.copy(a, z)
            directives("scout", p / "directives.md")
            print(k, "codex" if src.get(k, "").startswith("codex") else "claude")
    (b / "round1.json").write_text(json.dumps(st) + "\n")
    return 0


def regate(b: Path) -> int:
    st, txt, obj, drop = json.loads((b / "round1.json").read_text()), [], [], {}
    for k, s in st.items():
        p = b / f"repair_{k}"
        if s == "split":
            txt.append((p / "candidate.md").read_text() + "\n(unchanged: the gates disagree on its value)\n")
        elif s == "repair":
            a = b / f"repair_{k}.md"
            t = a.read_text(errors="replace") if a.exists() else ""
            d = re.search(r"""\bdropped:\s*["']?(\w[^"'\n]*)""", t)
            sec = sections(a).get(k)
            if d or not sec:
                drop[k] = "dropped by its author: " + d.group(1).strip() if d else "its repair returned no section"
                continue
            r = re.search(r"```repair\s*\n(.*?)```", t, re.S)
            txt.append(sec + "\nWhat changed:\n" + (r.group(1).strip() if r else "(not said)") + "\n")
        else:
            continue
        obj.append((p / "objections_gates.md").read_text())
    (b / "dropped.json").write_text(json.dumps(drop) + "\n")
    if not txt:
        print("none")
        return 0
    for g in ("codex", "claude"):
        p = b / f"gate_{g}" / "revise_1"
        p.mkdir(parents=True, exist_ok=True)
        (p / "candidate.md").write_text("\n".join(txt))
        (p / "objections.md").write_text("\n".join(obj))
        (p / "PROMPT.md").write_text(Path("prompts/value_gate_revise.md").read_text() + f"\nFiles of this round: revise_1/candidate.md ({len(txt)} candidate(s): judge "
                                     "each alone, one gate row for each) and revise_1/objections.md. This is the last repair.\n")
    print(len(txt))
    return 0


def result(b: Path) -> int:
    load = lambda n: json.loads((b / n).read_text()) if (b / n).exists() else {}
    cand, src, st, drop = sections(b / "candidates.md"), keys(b), load("round1.json"), load("dropped.json")
    g1, g2, out, n = both(b, "gate"), both(b, "regate"), [], 0
    one = lambda s: re.sub(r"\s+", " ", str(s or "")).strip()
    say = lambda x: f"{x.get('verdict', '?')} / {x.get('class', '?')}" if x else "no row"
    for k in cand:
        s, (c, l) = st.get(k, "?"), g1.get(k) or ({}, {})
        if k in drop:
            s = f"not adopted ({drop[k]})"
        elif s in ("repair", "split"):
            r = g2.get(k) or (None, None)
            if all(r):
                c, l = r
                s, acc = rule(c, l, is_math(cand[k])), [one(x.get("accept_if")) for x in r]
                if not s.startswith(("settled", "adopt", "derivation", "not adopted")) and any(acc):
                    s = "adopt with the gates' accept_if, verbatim" if all(acc) else "one sol / Sonnet call confirms the accept_if below; confirmed -> adopt with it, else " + (
                        s if s == "first test" else "not adopted")
                s = "not adopted (after its last repair)" if s in ("repair", "split") else s
            else:
                s = "UNKNOWN: a second-round gate row is missing"
        shut = s == "settled"                              # only a gate's cited passage closes the question; an author's drop does not
        n += not shut
        f = dict(re.findall(r"(?m)^- (\w+): (.*)$", cand[k]))
        more = "".join(f"; {w} {t}: {one(x.get(t))}" for w, x in (("Codex", c), ("Claude", l)) for t in ("missing", "design", "accept_if") if x.get(t))
        out += [f"## {k} ({src.get(k, '?')}): {one(f.get('title'))}", f"- Question: {one(f.get('root_question') or f.get('question'))}",
                "- 1 Is the question open: " + ("no, " + one(next(x["repair"] for x in (c, l) if answered(x))) if shut else "yes"),
                f"- 2 Does the answer hold: {say(c)} (Codex), {say(l)} (Claude); nearest: {one(c.get('nearest'))[:300]}; still open: {one(c.get('open'))[:300]}",
                f"- 3 What follows: **{s}**{more}", ""]
    left = leads(b)
    head = (f"{len(cand)} candidate(s), {n} with an open question. An open question whose answer was not adopted is still a gap (prompts/gap.md): report it as one." if n
            else "Every candidate's question is already answered, but the scouts left questions nobody judged (below): not \"no gap\"." if cand and left
            else "Every question found is already answered (cited below): \"no gap found\" may be said of this topic, with this file." if cand
            else "The scouts returned no candidate. That is not \"no gap\": their first passes and `leads:` (codex_1.md, codex.md, claude_1.md, claude.md) hold the questions they left.")
    (b / "result.md").write_text("\n".join([f"# Gap search: {(b / 'topic.txt').read_text().strip()}", "", head, "",
                                            "Next: PROCESS.md \"Step 1: Gap search\". The rows are applied as they stand; nothing is ranked or judged again.", "", *out,
                                            *(["## Left by the scouts under `leads:` (not judged by a gate)", *left, ""] if left else [])]))
    print(b / "result.md")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["new"] and len(a) == 3:
        sys.exit(new(a[1].strip(), a[2].strip()))
    F = {f.__name__: f for f in (readers, frontier, gates, apply, regate, result)}
    if len(a) != 2 or a[0] not in F:
        die(__doc__)
    sys.exit(F[a[0]](Path(a[1])))
