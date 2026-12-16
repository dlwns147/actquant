#!/bin/bash
# E-0128 p57 step 0 (gs15 aqrl_main, CPU only): tokenise the calib152 WikiText-2 draw (seed 0, 32 x 2048) -> p57/calib157_ids.pt. No GPU.
X=/SSD/actquant_rloop/E-0128; cd $X || exit 1; mkdir -p p57
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
python - <<'P'
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(0); starts = torch.randint(0, len(ids) - 2048, (32,), generator=g)
c = torch.stack([ids[s:s + 2048] for s in starts.tolist()]); torch.save(c, 'p57/calib157_ids.pt'); print(c.shape, starts[:4])
P
