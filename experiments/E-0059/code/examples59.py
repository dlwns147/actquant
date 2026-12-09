"""Quoted examples and failure types from results/outputs.jsonl -> results/examples.md.

Per task: failure-type counts per arm (ftype / subtype, cap hits, answers with markdown '*'); per restore arm and the
base: one win (arm correct where base3 is wrong; for base3: correct where nothing else... = an item it keeps) and one
loss (arm wrong where ref is correct), quoted with the first-answer-token signals (margin, log p gold first, top-5).
"""
import collections
import json

rows = [json.loads(x) for x in open("results/outputs.jsonl")]
by = collections.defaultdict(dict)
for r in rows:
    by[(r["task"], r["arm"])][r["pid"]] = r
L = []
for t in ("mkniah16k", "lookup8k"):
    L += [f"## {t}", "", "| arm | correct | wrong_record | malformed | malformed subtypes | cap hits | '*' in answer |",
          "|---|---|---|---|---|---|---|"]
    for arm in ("bf16", "ref", "base3", "base2", "spike", "fisher", "rand"):
        d = by.get((t, arm))
        if not d:
            continue
        ft = collections.Counter(x["ftype"] for x in d.values())
        sub = collections.Counter(x["subtype"] for x in d.values() if x["subtype"])
        L.append(f"| {arm} | {ft['correct']} | {ft['wrong_record']} | {ft['malformed']} | {dict(sub)} | "
                 f"{sum(x['stop'] == 'cap' for x in d.values())} | {sum('*' in x['answer'] for x in d.values())} |")
    L.append("")

    def q(x):
        return (f"`{x['pid']}` gold `{x['gold']}` -> `{x['answer']!r}` ({x['ftype']}), margin {x['margin']:.2f}, "
                f"log p(gold first) {x['gold_first_lp']:.2f}, depth {x['depth']:.2f}")
    for arm in ("base3", "spike", "fisher", "rand"):
        d, b, rf = by.get((t, arm), {}), by.get((t, "base3"), {}), by.get((t, "ref"), {})
        if not d:
            continue
        if arm == "base3":
            win = [p for p in d if d[p]["correct"] and rf.get(p, {}).get("correct")]
        else:
            win = [p for p in d if d[p]["correct"] and not b.get(p, {}).get("correct", 1)]
        loss = [p for p in d if not d[p]["correct"] and rf.get(p, {}).get("correct")]
        L.append(f"- **{arm}** wins{'' if arm == 'base3' else ' over base3'}: {len(win)}; losses vs ref: {len(loss)}")
        for p in sorted(win)[:1]:
            L.append(f"  - win: {q(d[p])}" + ("" if arm == "base3" else f"; base3 said `{b[p]['answer']!r}`"))
        for p in sorted(loss)[:2]:
            L.append(f"  - loss: {q(d[p])}; ref said `{rf[p]['answer']!r}` (margin {rf[p]['margin']:.2f})")
    L.append("")
open("results/examples.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
