"""E-0068 GSM8K items.
Verdict items: 300 GSM8K TEST ids never run by the project: test ids minus E-0054's subset200 (also E-0061's items) minus
E-0063's verdict draw (run by E-0064) minus any test idx found in a rows file of another experiment (scan below), then
sorted(random.Random(68068).sample(eligible, 300)). Written once to results/items.json and re-checked against the rule.
Smoke items: the first 2 ids of E-0066's GSM8K TRAIN list (never test items, so the 300 stay fresh)."""
import glob
import json
import os
import random

ROOT = "/SSD/actquant_rloop/work/rloop"
OUT = f"{ROOT}/experiments/E-0068/results/items.json"
SUB200 = "/SSD/actquant_rloop/E-0054/hybridquant/results/gsm8k_subset200.json"
E63 = f"{ROOT}/experiments/E-0063/results/verdict_draw.json"
E66 = f"{ROOT}/experiments/E-0066/results/items.json"
SEED, N, N_TEST = 68068, 300, 1319


def used_test():
    used = {"E-0054/E-0061 subset200": set(json.load(open(SUB200))["indices"][:200]),
            "E-0063 verdict draw (E-0064)": set(json.load(open(E63))["draw_ids"])}
    # E-0061 / E-0054 row files carry test idx; E-0063..E-0067 used train ids except the E-0064 test run (= draw above)
    for f in glob.glob(f"{ROOT}/experiments/E-0061/results/**/rows_gsm8k.jsonl", recursive=True) + \
            glob.glob(f"{ROOT}/experiments/E-0054/results/gsm8k/*.jsonl"):
        s = used.setdefault(f.replace(ROOT + "/experiments/", ""), set())
        for l in open(f):
            if l.strip():
                s.add(int(json.loads(l)["idx"]))
    for f in glob.glob(f"{ROOT}/experiments/E-0064/results/**/*.jsonl", recursive=True):
        s = set()
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("split") == "test" and "idx" in r:
                s.add(int(r["idx"]))
        if s:
            used[f.replace(ROOT + "/experiments/", "")] = s
    return used


def make():
    used = used_test()
    allu = set().union(*used.values())
    elig = sorted(set(range(N_TEST)) - allu)
    ids = sorted(random.Random(SEED).sample(elig, N))
    return {"split": "test", "n": N, "seed": SEED, "rule": "Random(68068).sample(test ids never run by the project)",
            "excluded": {k: len(v) for k, v in used.items()}, "n_excluded": len(allu), "n_eligible": len(elig),
            "ids": ids, "smoke_split": "train", "smoke_ids": json.load(open(E66))["ids"][:2]}


def ids(smoke=False):
    if not os.path.exists(OUT):
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(make(), open(OUT, "w"), indent=1)
    d = json.load(open(OUT))
    assert d["ids"] == make()["ids"], "items.json differs from the rule"
    return ("train", d["smoke_ids"]) if smoke else ("test", d["ids"])


def load(split, id_list):
    from datasets import load_dataset
    from hybridquant.eval import normalize_answer
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [(int(i), ds[int(i)]["question"], normalize_answer(ds[int(i)]["answer"].split("####")[-1])) for i in id_list]


if __name__ == "__main__":
    d = make()
    print(json.dumps({k: v for k, v in d.items() if k != "ids"}), d["ids"][:10])
    ids()
