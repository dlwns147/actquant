"""E-0147 p2: token ids of the 32 E-0145 windows per draw (E-0144 starts, wikitext-2 train, 2048 tokens) -> /SSD/actquant_rloop/E-0147/ids/s{S}.npy [32, 2048]. CPU."""
import sys, numpy as np, torch
from transformers import AutoTokenizer
from datasets import load_dataset
M4B = sys.argv[1]
tok = AutoTokenizer.from_pretrained(M4B)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
for s in (0, 1):
    st = torch.load(f'/SSD/actquant_rloop/E-0144/cal/k3_s{s}.pt', weights_only=False)['starts']
    np.save(f'/SSD/actquant_rloop/E-0147/ids/s{s}.npy', np.stack([ids[a:a + 2048].numpy() for a in st]))
print(len(ids))
# non-deciding check window: first start >= 1,000,000 at least 4096 tokens from every E-0144 start of both draws
allst = sorted(set(sum([torch.load(f'/SSD/actquant_rloop/E-0144/cal/k3_s{s}.pt', weights_only=False)['starts'] for s in (0, 1)], [])))
c = 1000000
while any(abs(c - x) < 4096 for x in allst): c += 4096
np.save('/SSD/actquant_rloop/E-0147/ids/check.npy', ids[c:c + 2048].numpy()[None]); print('check start', c)
