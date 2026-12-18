"""E-0152: 2 non-benchmark 16,384-token wikitext-2-train documents (not within 20K tokens of any E-0144 calibration start), plan files for base/x00..x23/ref. CPU."""
import sys, numpy as np, torch, json
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
allst = sorted(set(sum([torch.load(f'/SSD/actquant_rloop/E-0144/cal/k3_s{s}.pt', weights_only=False)['starts'] for s in (0, 1)], [])))
docs = []; st = []; c = 1100000
while len(docs) < 2:
    if all(abs(c - x) > 20000 for x in allst): docs.append(ids[c:c+16384].numpy()); st.append(c); c += 16384 + 20000
    else: c += 1000
np.save('/SSD/actquant_rloop/E-0152/ids/docs.npy', np.stack(docs)); print(len(ids), st)
json.dump(dict(source='wikitext-2-raw-v1 train, concatenated non-empty lines joined by \\n\\n, Qwen3.5-4B tokenizer', token_starts=st, length=16384), open('/SSD/actquant_rloop/work/rloop/experiments/E-0152/results/docs.json','w'))
C118 = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
def save(b, fn):
    plan = {}; off = 0
    for nm, H in zip(C118['names'], C118['H']): plan[nm] = (torch.tensor(b[off:off + H]), C118['w'][nm]); off += H
    torch.save({'class': 'GGA', 'bits': 4, 'group': C118['group'], 'pivots': 0, 'candidates': [int(x) for x in C118['widths']], 'plan': plan}, fn)
P = '/SSD/actquant_rloop/E-0152/plans'; base = np.load(f'{P}/bits_base.npy')
save(base, f'{P}/plan_base.pt'); save(np.full_like(base, 32), f'{P}/plan_ref.pt')
for n in range(24): save(np.load(f'{P}/bits_x{n:02d}.npy'), f'{P}/plan_x{n:02d}.pt')
print('ok')
