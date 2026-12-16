"""E-0128 p47 step 1 (gs15 aqrl_main, cwd E-0128, vllm-venv python): REAL 128-window WikiText-2 sample for actquant wt2_jsd_pp512_s128.
Tokenize the WikiText-2 raw TRAIN split once (rows joined with '\\n\\n', add_special_tokens=True, no chat template), cut the stream into floor(N/2048) non-overlapping grid slots,
take 128 slots chosen by a seed-0 permutation (random, non-overlapping offsets). prompt = first 1536 tokens, gen_ids = last 512 (scored). Writes p47/{traces_wt2,items_wt2}.json, calib ids, corpus_stats.json.
Same schema as p44_corpus.py (ids wt2|k)."""
import json, torch, os
from transformers import AutoTokenizer
from datasets import load_dataset
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; tok = AutoTokenizer.from_pretrained(M); L = 2048; NW = 512; NWIN = 128
d = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
ids = tok("\n\n".join(d['text']), return_tensors='pt', add_special_tokens=True).input_ids[0]
n = ids.numel() // L; g = torch.Generator().manual_seed(0); slots = torch.randperm(n, generator=g)[:NWIN].tolist()
os.makedirs('p47', exist_ok=True); tr, it, W = [], [], []
for k, s in enumerate(slots):
    w = ids[s * L:(s + 1) * L].tolist(); W.append(w); tr.append(dict(id=f'wt2|{k}', n_in=L - NW, n_gen=NW, finish='stop', gen_ids=w[L - NW:])); it.append(dict(id=f'wt2|{k}', user='', prompt_ids=w[:L - NW]))
json.dump(tr, open('p47/traces_wt2.json', 'w')); json.dump(it, open('p47/items_wt2.json', 'w')); torch.save(torch.tensor(W), 'p47/calib_wt2_ids.pt')
st = dict(total_tokens=int(ids.numel()), grid_slots=n, n_windows=len(W), scored_positions=len(W) * NW, slots=slots[:10], first_token_ids=[w[:6] for w in W[:3]], has_bos=bool(tok.bos_token_id is not None and any(w[0] == tok.bos_token_id for w in W)))
json.dump(st, open('p47/corpus_stats.json', 'w')); print(json.dumps(st))
