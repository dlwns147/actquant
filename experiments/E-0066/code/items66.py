"""E-0066 items: 100 GSM8K TRAIN items (never test). = E-0063's 40 dev ids (results/dev_ids.json) + 60 more train ids
drawn with random.Random(66000) from the remaining train ids. Deterministic; written once to results/items.json."""
import json
import os
import random

E63_DEV = "/SSD/actquant_rloop/work/rloop/experiments/E-0063/results/dev_ids.json"
OUT = "/SSD/actquant_rloop/work/rloop/experiments/E-0066/results/items.json"
N_TRAIN = 7473


def make():
    dev = list(json.load(open(E63_DEV))["ids"])
    assert len(dev) == 40
    rest = sorted(set(range(N_TRAIN)) - set(dev))
    extra = sorted(random.Random(66000).sample(rest, 60))
    ids = dev + extra
    assert len(set(ids)) == 100
    return {"split": "train", "n": 100, "rule": "E-0063 dev 40 + Random(66000).sample(other train ids, 60)", "ids": ids}


def ids():
    if not os.path.exists(OUT):
        json.dump(make(), open(OUT, "w"))
    d = json.load(open(OUT))
    assert d == make(), "items.json differs from the rule"
    return d["ids"]


def load(id_list):
    from datasets import load_dataset
    from hybridquant.eval import normalize_answer
    ds = load_dataset("openai/gsm8k", "main", split="train")
    assert len(ds) == N_TRAIN
    return [(int(i), ds[int(i)]["question"], normalize_answer(ds[int(i)]["answer"].split("####")[-1])) for i in id_list]


if __name__ == "__main__":
    print(len(ids()), ids()[:5])
