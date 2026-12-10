"""E-0091 items -> $ITEMS/{dense,hybrid}.json and smoke_{dense,hybrid}.json (large: prompt texts), index + sha256 -> results/items/info.json.
Per model (its own tokenizer, chat template, non-thinking), 40 items per task x input length:
  vt, mk3   L = 16384 / 32768 (fit incl. the cap reserve), seed 91091*100 + 10*task + length index (E-0083 83xxx, E-0085 85020 not reused)
  qa1-qa3   official 16k / 32k files, indices random.Random(91091 + 10*task + length index).sample(range(100), 40), same for both models
  html_0.5k L=16384: every item with prompt tokens in [16384, 32768) (fewer than 40 exist; listed in results/prep)
  html_2k   L=16384: random.Random(91091).sample of the items in [16384, 32768), 40
  html_2k   L=32768: every item with prompt tokens in [32768, 40960 - 3072) (Qwen3-8B max positions 40960 minus the 3072 cap)
Smoke (never in the full run): 2 items per task from other seeds / indices / items (html_0.5k smoke: items in [12000, 16384))."""
import hashlib, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks91 as T
from transformers import AutoTokenizer
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; ITEMS = '/SSD/actquant_rloop/E-0091/items'; os.makedirs(ITEMS, exist_ok=True); os.makedirs(f'{E}/results/items', exist_ok=True)
TOK = dict(dense='/SSD/huggingface/Qwen/Qwen3-8B', hybrid='/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
LS = (16384, 32768); info = {}
lp = {tr: T.longproc(tr)[0] for tr in ('0.5k', '2k')}
for m, p in TOK.items():
    tok = AutoTokenizer.from_pretrained(p); full, smoke = [], []
    for ti, t in enumerate(('vt', 'mk3')):
        for li, L in enumerate(LS):
            full += T.ruler(t, L, 40, tok, 91091 * 100 + 10 * ti + li); smoke += T.ruler(t, L, 1, tok, 91091 * 100 + 50 + 10 * ti + li)
    for ti, t in enumerate(('qa1', 'qa2', 'qa3')):
        for li, L in enumerate(LS):
            pick = sorted(random.Random(91091 + 10 * ti + li).sample(range(100), 40)); full += T.babilong(t, L, 40, tok, None, pick)
            smoke += T.babilong(t, L, 1, tok, None, [min(set(range(100)) - set(pick))])
    for tr, d in lp.items():
        P = [dict(task=f'html_{tr}', prompt=T.chat(tok, x['input_prompt']), gold=[x['reference_output']], lp_task_id=x['item']['task_id'], website=x['item']['website_id'])
             for x in d]
        n = [T.ntok(tok, x['prompt']) for x in P]
        def sel(lo, hi): return [i for i in range(len(P)) if lo <= n[i] < hi]
        def add(dst, ids, L):
            for i in ids: dst.append(dict(P[i], id=f'html_{tr}|{L}|{P[i]["lp_task_id"]}', L=L))
        if tr == '0.5k':
            add(full, sel(16384, 32768), 16384); add(smoke, sel(12000, 16384)[:2], 16384)
        else:
            b = sel(16384, 32768); pk = sorted(random.Random(91091).sample(b, min(40, len(b))))
            add(full, pk, 16384); add(full, sel(32768, 40960 - 3072), 32768); add(smoke, [i for i in b if i not in pk][:2], 16384)
    for x in full + smoke:
        x['cap'] = T.CAPS[x['task']]; x['tier'] = T.TIER[x['task']]; x['n_in'] = T.ntok(tok, x['prompt'])
    for i, x in enumerate(full): x['idx'] = i
    for i, x in enumerate(smoke): x['idx'] = 900000 + i
    assert len({x['id'] for x in full}) == len(full) and not {x['id'] for x in full} & {x['id'] for x in smoke}
    for nm, its in ((m, full), (f'smoke_{m}', smoke)):
        fn = f'{ITEMS}/{nm}.json'; s = json.dumps(its); open(fn, 'w').write(s)
        cnt = {}
        for x in its:
            k = f"{x['task']}|{x['L']}"; c = cnt.setdefault(k, dict(n=0, n_in=[])); c['n'] += 1; c['n_in'].append(x['n_in'])
        for c in cnt.values(): v = np.array(c.pop('n_in')); c.update(in_min=int(v.min()), in_med=int(np.median(v)), in_max=int(v.max()))
        info[nm] = dict(path=fn, sha256=hashlib.sha256(s.encode()).hexdigest(), n=len(its), cells=cnt)
        print(nm, json.dumps(info[nm]['cells']), flush=True)
json.dump(info, open(f'{E}/results/items/info.json', 'w'), indent=1)
