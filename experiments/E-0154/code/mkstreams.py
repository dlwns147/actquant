"""E-0154: WikiText-2 train streams (generic text only). Tokenizer of the W4 model; each stream = 16,385 consecutive ids (16,384 inputs + next-token targets),
start chosen by seeded draw (seed 154000+k), not overlapping the 32 Eq. 8 windows (calib152 draw: torch.randint(0, len-2048, (32,), Generator seed 0)) nor another stream.
usage: python mkstreams.py <nstreams> <outdir>"""
import sys, json, torch
from datasets import load_dataset
from transformers import AutoTokenizer
n = int(sys.argv[1]); out = sys.argv[2]
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g0 = torch.Generator().manual_seed(0); eq8 = torch.randint(0, len(ids) - 2048, (32,), generator=g0).tolist()
busy = [(s, s + 2048) for s in eq8]; L = 16385; meta = []
for k in range(n):
    g = torch.Generator().manual_seed(154000 + k)
    while True:
        s = int(torch.randint(0, len(ids) - L, (1,), generator=g))
        if all(s + L <= b0 or s >= b1 for b0, b1 in busy): break
    busy.append((s, s + L)); torch.save(dict(ids=ids[s:s + L].tolist(), start=s, seed=154000 + k), f'{out}/stream{k}.pt'); meta.append(dict(k=k, start=s, seed=154000 + k))
json.dump(dict(total_ids=len(ids), eq8_starts=eq8, streams=meta), open(f'{out}/streams.json', 'w'), indent=1); print(len(ids), meta)
