"""120 MATH TEST problems, level 4-5, not in MATH-500 (whitespace-stripped problem text), with a boxed gold:
sorted(random.Random(78078).sample(eligible, 120)). Global idx = E-0074 subject order, then row order. Smoke: 2 MATH TRAIN
items (E-0074 dev ids)."""
import json, os, random
import mathitems as I, mathscore as M
OUT = os.path.join(os.environ["E78"], "results/items.json")


def test_rows():
    from datasets import load_dataset
    rows = []
    for s in I.SUBJ:
        for r in load_dataset("EleutherAI/hendrycks_math", s, split="test"):
            rows.append((len(rows), r["problem"], M.last_boxed(r["solution"]), s, r["level"]))
    return rows


def make():
    from datasets import load_dataset
    key = lambda t: "".join(t.split())
    rows = test_rows()
    m5 = {key(r["problem"]) for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    hit = {key(r[1]) for r in rows} & m5
    el = [r[0] for r in rows if r[4] in ("Level 4", "Level 5") and r[2] is not None and key(r[1]) not in m5]
    return dict(seed=78078, n_test=len(rows), n_math500_texts=len(m5), n_math500_matched=len(hit), n_eligible=len(el),
                ids=sorted(random.Random(78078).sample(el, 120)))


def load(smoke=False):
    if smoke:
        return I.load(I.dev_ids()[:2])
    if not os.path.exists(OUT):
        json.dump(make(), open(OUT, "w"))
    rows = test_rows()
    return [rows[i] for i in json.load(open(OUT))["ids"]]


if __name__ == "__main__":
    load(); d = json.load(open(OUT)); print({k: v for k, v in d.items() if k != "ids"})
