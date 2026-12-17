"""E-0140: the 2K calibration set of arm A (E-0138 calib138.py --mode wt2: 32 x 2048 WikiText-2 train, seed 0) as trace/item files for the harness."""
import json, sys, torch
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3.5-4B')
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
starts = torch.randint(0, len(ids) - 2048, (32,), generator=torch.Generator().manual_seed(0))
tr, it = [], []
for s in starts.tolist():
    i = f"wt2@{s}"; x = ids[s:s + 2048].tolist()  # prompt = first 64 tokens (a 1-token prompt breaks the harness bookkeeping)
    tr.append(dict(id=i, n_in=64, gen_ids=x[64:])); it.append(dict(id=i, prompt_ids=x[:64]))
json.dump(tr, open(sys.argv[1] + '_traces.json', 'w')); json.dump(it, open(sys.argv[1] + '_items.json', 'w'))
print(len(tr), sum(len(t['gen_ids']) for t in tr))
