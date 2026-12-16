"""E-0128 p44 step 1 (gs15 aqrl_main, cwd E-0128, vllm-venv python): actquant wt2_jsd_pp512_s128 data side, built exactly like search utils/data.py get_wikitext2_trainenc(seed=0, n_sample=128, seqlen=2048):
WikiText-2 raw TRAIN, datasets.shuffle(seed=0), first 128 text ROWS joined with '\\n\\n', tokenized (add_special_tokens=True; Qwen has no BOS), cut into floor(n/2048) windows of 2048 tokens.
(NOTE: this yields only a handful of windows, not 128: the loader joins 128 rows and reslices.) NO chat template: prompt = first 1536 tokens of the window, trace gen_ids = last 512 tokens (scored window).
Writes p44/traces_wt2.json (id,n_in,n_gen,finish,gen_ids), p44/items_wt2.json (id, prompt_ids), p44/calib_wt2_ids.pt, p44/corpus_stats.json."""
import json, torch, os
from transformers import AutoTokenizer
from datasets import load_dataset
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; tok = AutoTokenizer.from_pretrained(M); L = 2048; NW = 512
d = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train').shuffle(seed=0)
ids = tok("\n\n".join(d[:128]['text']), return_tensors='pt', add_special_tokens=True).input_ids
n = ids.numel() // L; W = ids[:, :n * L].reshape(n, L); os.makedirs('p44', exist_ok=True)
tr, it = [], []
for k in range(n):
    w = W[k].tolist(); tr.append(dict(id=f'wt2|{k}', n_in=L - NW, n_gen=NW, finish='stop', gen_ids=w[L - NW:])); it.append(dict(id=f'wt2|{k}', user='', prompt_ids=w[:L - NW]))
json.dump(tr, open('p44/traces_wt2.json', 'w')); json.dump(it, open('p44/items_wt2.json', 'w')); torch.save(W, 'p44/calib_wt2_ids.pt')
st = dict(total_tokens=int(ids.numel()), n_windows=n, scored_positions=n * NW, first_token_ids=W[:, :6].tolist(), has_bos=bool(tok.bos_token_id is not None and (W[:, 0] == tok.bos_token_id).any()))
json.dump(st, open('p44/corpus_stats.json', 'w')); print(json.dumps(st))
