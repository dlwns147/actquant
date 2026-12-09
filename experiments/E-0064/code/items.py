"""E-0064 item loader (prereg code change i). GSM8K 'main' from the local HF datasets cache.
- test split: the 300 verdict ids are E-0063's results/verdict_draw.json["draw_ids"] (never run before E-0064's full run).
- train split: E-0063's 40 dev ids (results/dev_ids.json; used here only for sanity / smoke).
load(split, ids) -> [(idx, question, gold)], gold = hybridquant normalize_answer(text after '####').
check_loader() verifies the test split against one known question (test[0], the ducks / eggs item, gold 18)."""
import json
from hybridquant.eval import normalize_answer

E63 = "/SSD/actquant_rloop/work/rloop/experiments/E-0063/results"
VERDICT_DRAW = f"{E63}/verdict_draw.json"
DEV_IDS = f"{E63}/dev_ids.json"
KNOWN = {"idx": 0, "starts": "Janet’s ducks lay 16 eggs per day", "gold": "18"}


def dataset(split):
    from datasets import load_dataset
    return load_dataset("openai/gsm8k", "main", split=split)


def ids_for(split):
    if split == "test":
        return list(json.load(open(VERDICT_DRAW))["draw_ids"])
    return list(json.load(open(DEV_IDS))["ids"])


def load(split, ids):
    ds = dataset(split)
    return [(int(i), ds[int(i)]["question"], normalize_answer(ds[int(i)]["answer"].split("####")[-1])) for i in ids]


def check_loader():
    ds = dataset("test")
    q, g = ds[KNOWN["idx"]]["question"], normalize_answer(ds[KNOWN["idx"]]["answer"].split("####")[-1])
    return {"n_test": len(ds), "idx": KNOWN["idx"], "question_head": q[:60], "gold": g,
            "pass": len(ds) == 1319 and q.startswith(KNOWN["starts"]) and g == KNOWN["gold"]}
