"""E-0091 step 1: list LongProc tasks x output tiers and their prompt lengths (Qwen3-8B and Qwen3.5-4B tokenizers, chat template,
non-thinking) -> results/prep/longproc_lengths.json. Official GitHub release (commit in the file), official loader."""
import json, sys, numpy as np
R = '/SSD/huggingface/datasets/E-0091/LongProc_repo'; sys.path.insert(0, R)
from longproc.longproc_data import load_longproc_data
from transformers import AutoTokenizer
toks = {'Qwen3-8B': AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'), 'Qwen3.5-4B': AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')}
out = {}
for t, tiers in dict(html_to_tsv=['0.5k', '2k', '8k'], pseudo_to_code=['0.5k', '2k'], path_traversal=['0.5k', '2k', '8k'], tom_tracking=['0.5k', '2k', '8k'],
                     countdown=['0.5k', '2k', '8k'], travel_planning=['2k', '8k']).items():
    for tr in tiers:
        d, _ = load_longproc_data(f'{t}_{tr}', R + '/data'); row = dict(n=len(d))
        for m, tk in toks.items():
            L = np.array([len(tk(x['input_prompt']).input_ids) for x in d]); O = np.array([len(tk(x['reference_output']).input_ids) for x in d])
            row[m] = dict(in_min=int(L.min()), in_med=int(np.median(L)), in_max=int(L.max()), n_ge16k=int((L >= 16000).sum()), n_ge32k=int((L >= 32000).sum()),
                          out_med=int(np.median(O)), out_max=int(O.max()))
        out[f'{t}_{tr}'] = row; print(t, tr, json.dumps(row), flush=True)
json.dump(out, open('results/prep/longproc_lengths.json', 'w'), indent=1)
