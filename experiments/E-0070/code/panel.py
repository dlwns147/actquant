"""E-0070 frozen panel (prereg 'Units and size'): inventory, eligibility by length, source-balanced draw.

Frame:
  PG-19 test + validation books (deepmind/pg19 splits; text from the parquet mirror emozilla/pg19, ids = Gutenberg ids
  from the url, checked equal to deepmind/pg19 data/{test,validation}_files.txt);
  FreeLaw opinions of pile-val (mit-han-lab/pile-val-backup validation, pile_set_name 'FreeLaw');
  minus E-0069's documents (its 64 units and also its 2 smoke dev documents; matched by pile index, and for PG-19 by a
  text-prefix check of E-0069's pile-val Gutenberg documents against each book).
Eligible: >= min_tokens_eligible Qwen3.5 tokens, tested by the tokenizer on every in-frame document (no character
pre-filter; exec_2 / launch_1 issue 2) (results/clock.json: 4096 + 1024 + D_max + 1). One window per document:
its first min_tokens_eligible tokens.
Draw: numpy default_rng(70070); per source in the order (pg19, freelaw): all eligible ids if <= 200, else
rng.choice(n, 200, replace=False) (sorted by inventory order).
Dev documents for the smoke (never verdict): pile-val 'Gutenberg (PG-19)' documents (not in the frame) with enough tokens,
not among E-0069's, whose text prefix does not occur in any PG-19 test / validation book: the first two in dataset order.
Writes results/panel.json, results/panel_ids.pt {ids, meta}, results/dev_ids.pt {ids, meta}.
usage: python code/panel.py <clock.json> <results dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, concatenate_datasets
from transformers import AutoTokenizer

PV = "/SSD/huggingface/datasets/mit-han-lab___pile-val-backup/default/0.0.0/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4/"
PG = "/SSD/huggingface/datasets/emozilla_pg19/data/"
PGL = "/SSD/huggingface/datasets/deepmind_pg19_lists/data/"
E69 = "/SSD/actquant_rloop/work/rloop/experiments/E-0069/results/docs.pt"
CAP, SEED = 200, 70070


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main(clock_json, out):
    L = json.load(open(clock_json))["min_tokens_eligible"]
    tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
    tok2 = AutoTokenizer.from_pretrained(os.environ["M2B"])

    def ntok(text, need):
        """first `need` token ids if the text has that many, else None (tokenizes a growing character prefix)."""
        n = need * 6
        while True:
            ids = tok(text[:n], add_special_tokens=False)["input_ids"]
            if len(ids) > need or n >= len(text):
                return ids[:need] if len(ids) >= need else None
            n *= 2

    e69 = torch.load(E69)["meta"]
    e69_idx = {m["pile_index"] for m in e69}
    pv = concatenate_datasets([Dataset.from_file(f) for f in sorted(glob.glob(PV + "pile-val-backup-validation-*.arrow"))])
    metas = pv["meta"]
    e69_pg_prefix = [norm(pv[m["pile_index"]]["text"][:2000])[:300] for m in e69 if m["source"] == "pg19"]
    inv = {"pg19": [], "freelaw": []}
    counts = {}
    # PG-19 test + validation
    books = []
    for split in ("test", "validation"):
        df = pd.read_parquet(glob.glob(PG + f"{split}-*.parquet")[0])
        lst = sorted(l.strip().split("/")[1][:-4] for l in open(PGL + f"{split}_files.txt") if l.strip())
        gids = [u.rstrip("/").split("/")[-1] for u in df["url"]]
        assert sorted(gids) == lst, f"{split}: mirror ids differ from deepmind/pg19 list"
        for g, t, ti in zip(gids, df["text"], df["short_book_title"]):
            books.append((split, g, t, ti))
    counts["pg19_frame"] = len(books)
    overlap = 0
    for split, g, t, ti in books:
        head = norm(t[:400000])
        if any(p and p in head for p in e69_pg_prefix):
            overlap += 1
            continue
        ids = ntok(t, L)
        if ids is not None:
            inv["pg19"].append((dict(doc=f"pg19-{g}", source="pg19", pg19_split=split, gutenberg_id=g, title=ti,
                                     n_chars=len(t)), ids))
    counts["pg19_excluded_e69_overlap"] = overlap
    counts["pg19_eligible"] = len(inv["pg19"])
    # FreeLaw (pile-val)
    fl = [i for i, m in enumerate(metas) if m["pile_set_name"] == "FreeLaw"]
    counts["freelaw_frame"] = len(fl)
    counts["freelaw_excluded_e69"] = sum(i in e69_idx for i in fl)
    tokd = 0
    for i in fl:
        if i in e69_idx:
            continue
        t = pv[i]["text"]
        tokd += 1                        # launch_1 issue 2: every in-frame opinion gets the tokenizer length test
        ids = ntok(t, L)
        if ids is not None:
            inv["freelaw"].append((dict(doc=f"freelaw-{i}", source="freelaw", pile_index=i, n_chars=len(t)), ids))
    counts["freelaw_tokenized"] = tokd
    counts["freelaw_eligible"] = len(inv["freelaw"])
    rng = np.random.default_rng(SEED)
    panel = []
    for s in ("pg19", "freelaw"):
        n = len(inv[s])
        pick = list(range(n)) if n <= CAP else sorted(rng.choice(n, CAP, replace=False).tolist())
        panel += [inv[s][j] for j in pick]
        counts[f"{s}_panel"] = len(pick)
    # tokenizer identity check (2B == 4B) on panel windows
    for m, ids in panel[:3] + panel[-3:]:
        assert tok2.decode(ids) == tok.decode(ids) and tok2(tok.decode(ids), add_special_tokens=False)["input_ids"][:50] \
            == tok(tok.decode(ids), add_special_tokens=False)["input_ids"][:50]
    torch.save(dict(ids=torch.tensor([ids for _, ids in panel]), meta=[m for m, _ in panel]),
               os.path.join(out, "panel_ids.pt"))
    # dev documents (smoke only)
    allpg = [norm(t[:400000]) for _, _, t, _ in books]
    dev = []
    for i, m in enumerate(metas):
        if m["pile_set_name"] != "Gutenberg (PG-19)" or i in e69_idx:
            continue
        t = pv[i]["text"]
        if len(t) < 2 * L:
            continue
        p = norm(t[:2000])[:300]
        if any(p in b for b in allpg):
            continue
        ids = ntok(t, L)
        if ids is not None:
            dev.append((dict(doc=f"devpg-{i}", source="dev_pile_gutenberg", pile_index=i, split="dev"), ids))
        if len(dev) == 2:
            break
    torch.save(dict(ids=torch.tensor([ids for _, ids in dev]), meta=[m for m, _ in dev]), os.path.join(out, "dev_ids.pt"))
    res = dict(min_tokens_eligible=L, seed=SEED, cap_per_source=CAP, counts=counts,
               panel=[m["doc"] for m, _ in panel], panel_meta=[m for m, _ in panel],
               eligible_not_drawn={s: [m["doc"] for m, _ in inv[s] if m["doc"] not in {p["doc"] for p, _ in panel}]
                                   for s in inv},
               dev=[m["doc"] for m, _ in dev],
               sources=dict(pg19="deepmind/pg19 test+validation (text: emozilla/pg19 parquet mirror)",
                            freelaw="mit-han-lab/pile-val-backup validation, FreeLaw"))
    json.dump(res, open(os.path.join(out, "panel.json"), "w"), indent=1)
    print(json.dumps(dict(L=L, counts=counts, dev=res["dev"]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
