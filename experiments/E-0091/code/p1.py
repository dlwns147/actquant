"""E-0091 probe p1 (tokenizer only, no GPU): html_to_tsv 2k/8k docs; k = 8, 64, all prompts; allowances; eligibility; projected GPU-h -> results/probes/p1.{json,md}."""
import json, sys, random, numpy as np, collections
R = '/SSD/huggingface/datasets/E-0091/LongProc_repo'; sys.path.insert(0, R)
from longproc.longproc_data import load_longproc_data
from transformers import AutoTokenizer
MODELS = {'Qwen3-8B': ('/SSD/huggingface/Qwen/Qwen3-8B', 40960), 'Qwen3.5-4B': ('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B', 262144)}
CAPK = 8192; MARGIN = 1.5
def req(k, a, b):
    return (f"\n\n[ROW RANGE] Output only rows {a} to {b} (1-indexed, counted from the first data row after the header, in the order they appear on the webpage); "
            f"do not output any other row. Keep the header line.\n") if k != 'all' else ''
def variants(x, seed):
    ref = x['reference_output']; lines = ref.split('\n'); head, rows = lines[0], [l for l in lines[1:] if l.strip()]
    n = len(rows); rng = random.Random(seed); r = rng.randrange(n); nb = max(n // 8, 1); b = min(r // 8, nb - 1); a0, a1 = b * 8, (n if b == nb - 1 else b * 8 + 8)
    V = {'8': (x['input_prompt'] + req('8', a0 + 1, a1), '\n'.join([head] + rows[a0:a1])),
         '64': (x['input_prompt'] + req('64', 1, min(64, n)), '\n'.join([head] + rows[:64])),
         'all': (x['input_prompt'], ref)}
    return n, V
out = {}
for m, (path, W) in MODELS.items():
    tk = AutoTokenizer.from_pretrained(path)
    ids = lambda s: len(tk(s, add_special_tokens=False).input_ids)
    chat = lambda u: ids(tk.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    docs = []
    for tr in ('2k', '8k'):
        d, _ = load_longproc_data(f'html_to_tsv_{tr}', R + '/data')
        for x in d:
            seed = 91091 * 7 + int(x['item']['task_id'].__hash__() % 1000003) if False else sum(map(ord, f"{tr}{x['item']['task_id']}")) + 91091
            n, V = variants(x, seed)
            P = {k: chat(v[0]) for k, v in V.items()}
            if min(P.values()) < 16000 or n < 64: 
                docs.append(dict(tier=tr, id=x['item']['task_id'], rows=n, skip=True, P=P)); continue
            G = {k: ids(v[1]) for k, v in V.items()}
            docs.append(dict(tier=tr, id=x['item']['task_id'], rows=n, P=P, G=G, skip=False, site=x['item']['website_id']))
    cand = [d for d in docs if not d['skip']]
    out[m] = dict(window=W, n_all=len(docs), n_prompt_ge16k=sum(1 for d in docs if min(d['P'].values()) >= 16000), n_rows_ge64_and_ge16k=len(cand), docs=docs)
json.dump(out, open('results/probes/p1_raw.json', 'w'))
