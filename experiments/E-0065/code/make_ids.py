"""100 GSM8K TRAIN dev ids: random.Random(6500).sample(range(7473), 100), sorted. No test item is used."""
import json, os, random
from datasets import load_dataset

n_train = len(load_dataset("openai/gsm8k", "main", split="train"))
assert n_train == 7473, n_train
ids = sorted(random.Random(6500).sample(range(n_train), 100))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dev_ids.json")
json.dump({"split": "train", "seed": 6500, "n": 100, "ids": ids}, open(out, "w"))
print(ids[:10], len(ids))
