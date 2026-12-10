"""E-0091 step 1b: html_to_tsv items per input bin (Qwen3-8B / Qwen3.5-4B chat-template tokens) and output tier -> results/prep/longproc_bins.json."""
import json, sys, numpy as np
R = '/SSD/huggingface/datasets/E-0091/LongProc_repo'; sys.path.insert(0, R)
from longproc.longproc_data import load_longproc_data
from transformers import AutoTokenizer
toks = {'Qwen3-8B': AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'), 'Qwen3.5-4B': AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')}
B = [(12000, 16000), (14000, 18000), (16000, 24000), (16000, 32000), (24000, 32000), (28000, 36000), (32000, 40000), (32000, 64000)]
out = {}
for tr in ('0.5k', '2k', '8k'):
    d, _ = load_longproc_data(f'html_to_tsv_{tr}', R + '/data')
    for m, tk in toks.items():
        L = np.array([len(tk(tk.apply_chat_template([{'role': 'user', 'content': x['input_prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids) for x in d])
        out[f'{tr}|{m}'] = {f'{a}-{b}': int(((L >= a) & (L < b)).sum()) for a, b in B}
        out[f'{tr}|{m}']['websites_16-32k'] = len({x['item']['website_id'] for x, l in zip(d, L) if 16000 <= l < 32000})
        print(tr, m, out[f'{tr}|{m}'], flush=True)
json.dump(out, open('results/prep/longproc_bins.json', 'w'), indent=1)
