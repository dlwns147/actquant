"""E-0069 document selection (development documents only; no verdict data).

pile-val-backup (mit-han-lab) validation split, sources 'Gutenberg (PG-19)' (book prose) and 'FreeLaw' (long
report-style legal opinions, the closest report-style source present locally; gov_report itself is the J corpus).
AWQ calibration (llm-awq get_calib_dataset) skips every pile-val sample longer than 512 tokens, so no document of
>= 6145 tokens here was ever a calibration sample.
Rule: in dataset order, the first 33 documents of each source with >= 6145 Qwen3.5 tokens; per source the first 32
are the 64 units, the 33rd of each source is a dev document (smoke only). Each document is cut to its first 6145
tokens: 4096 prefill + 2048 teacher-forced decode steps (step i feeds token 4096+i, scores token 4097+i).
Writes results/docs.pt {ids: LongTensor[66, 6145], meta: list of dicts}.
"""
import glob
import os
import sys

import torch
from datasets import Dataset, concatenate_datasets
from transformers import AutoTokenizer

D = "/SSD/huggingface/datasets/mit-han-lab___pile-val-backup/default/0.0.0/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4/"
L = 6145
PER = 33
SRC = {"Gutenberg (PG-19)": "pg19", "FreeLaw": "freelaw"}
out = sys.argv[1]
tok = AutoTokenizer.from_pretrained(os.environ["M2B"])
ds = concatenate_datasets([Dataset.from_file(f) for f in sorted(glob.glob(D + "pile-val-backup-validation-*.arrow"))])
metas = ds["meta"]
got = {s: [] for s in SRC.values()}
for i, m in enumerate(metas):
    s = SRC.get(m["pile_set_name"])
    if s is None or len(got[s]) >= PER:
        continue
    t = ds[i]["text"]
    if len(t) < L * 2:
        continue
    ids = tok(t, add_special_tokens=False)["input_ids"]
    if len(ids) >= L:
        got[s].append((i, ids[:L], len(ids)))
    if all(len(v) >= PER for v in got.values()):
        break
rows, meta = [], []
for split in ("unit", "dev"):
    for s, v in got.items():
        sel = v[:PER - 1] if split == "unit" else v[PER - 1:]
        for j, (i, ids, n) in enumerate(sel):
            rows.append(torch.tensor(ids))
            meta.append(dict(doc=f"{s}-{i}", source=s, pile_index=i, n_tokens_full=n, split=split))
torch.save(dict(ids=torch.stack(rows), meta=meta), out)
print({s: len(v) for s, v in got.items()}, "rows", len(rows))
