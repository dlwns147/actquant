"""E-0091 revision 5 items -> /SSD/actquant_rloop/E-0091/items/r5_{dense,hybrid}.json (+ r5_smoke_*), index -> results/items/r5_info.json.
Cell A (long input / medium output): LongProc html_to_tsv_2k, every item whose formatted prompt (chat template, non-thinking, model's own
  tokenizer) is in [16000, 24000) (the edges of the prereg counts); output budget = min(3072 (HELMET native 2k cap), ceil(1.5 x longest gold output tokens in the cell)).
Cell B (medium input / long output): LongProc countdown_8k, all 200 items; decode cap 9216 (prereg review 5).
Order: per model x cell, ids sorted, then random.Random(91092).shuffle; positions 0-7 = timing (pilot), 8.. = rest.
Smoke (never in a cell): A = 2 html_2k items with prompt in [14000, 16000); B = 2 countdown_0.5k items (seeded pick)."""
import hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks91 as T
from transformers import AutoTokenizer
from longproc.longproc_data import load_longproc_data
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; ITEMS = '/SSD/actquant_rloop/E-0091/items'
TOK = dict(dense='/SSD/huggingface/Qwen/Qwen3-8B', hybrid='/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
LO, HI, CAP_A_NATIVE, CAP_B = 16000, 24000, 3072, 9216   # the prereg counts (52 / 42) use these edges (results/prep/longproc_bins.json)
html, _ = load_longproc_data('html_to_tsv_2k', T.LP + '/data')
cd8, _ = load_longproc_data('countdown_8k', T.LP + '/data'); cd05, _ = load_longproc_data('countdown_0.5k', T.LP + '/data')
info = {}
for m, p in TOK.items():
    tok = AutoTokenizer.from_pretrained(p); nt = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    A, As, B, Bs = [], [], [], []
    for x in html:
        pr = T.chat(tok, x['input_prompt']); n = nt(pr); tid = x['item']['task_id']
        it = dict(task='html_2k', cell='A', tier='medium_out', id=f'A|{tid}', lp_task_id=tid, website=x['item']['website_id'], prompt=pr,
                  gold=[x['reference_output']], n_in=n, gold_tok=nt(x['reference_output']))
        if LO <= n < HI: A.append(it)
        elif 14000 <= n < LO: As.append(dict(it, id=f'As|{tid}'))
    capA = min(CAP_A_NATIVE, math.ceil(1.5 * max(x['gold_tok'] for x in A)))
    def cd(x, i, cell, pre):
        pr = T.chat(tok, x['input_prompt']); d = x['item']
        return dict(task='countdown', cell=cell, tier='long_out', id=f'{pre}|{i}', src_index=i, nums=d['nums'], target=d['target'], prompt=pr,
                    gold=[x['reference_output']], n_in=nt(pr), gold_tok=nt(x['reference_output']))
    B = [cd(x, i, 'B', 'B') for i, x in enumerate(cd8)]
    sm_b = sorted(random.Random(91093).sample(range(len(cd05)), 2)); Bs = [cd(cd05[i], i, 'B', 'Bs05') for i in sm_b]
    As = sorted(As, key=lambda x: x['id'])[:2]
    for cell, its, cap in (('A', A, capA), ('B', B, CAP_B)):
        its.sort(key=lambda x: x['id']); random.Random(91092).shuffle(its)
        for k, x in enumerate(its): x.update(order=k, phase='timing' if k < 8 else 'rest', cap=cap)
    for x in As: x.update(order=-1, phase='smoke', cap=capA)
    for x in Bs: x.update(order=-1, phase='smoke', cap=CAP_B)
    full = A + B; smoke = As + Bs
    for i, x in enumerate(full): x['idx'] = i; x['L'] = x['cell']
    for i, x in enumerate(smoke): x['idx'] = 900000 + i; x['L'] = x['cell']
    assert len({x['id'] for x in full}) == len(full)
    for nm, its in ((f'r5_{m}', full), (f'r5_smoke_{m}', smoke)):
        s = json.dumps(its); open(f'{ITEMS}/{nm}.json', 'w').write(s)
        cells = {}
        for c in ('A', 'B'):
            cc = [x for x in its if x['cell'] == c]
            if cc:
                cells[c] = dict(n=len(cc), cap=cc[0]['cap'], in_min=min(x['n_in'] for x in cc), in_max=max(x['n_in'] for x in cc),
                                gold_tok_min=min(x['gold_tok'] for x in cc), gold_tok_max=max(x['gold_tok'] for x in cc),
                                gold_tok_med=sorted(x['gold_tok'] for x in cc)[len(cc) // 2], websites=len({x.get('website') for x in cc}),
                                timing_ids=[x['id'] for x in sorted(cc, key=lambda x: x['order'])[:8]] if not nm.startswith('r5_smoke') else [x['id'] for x in cc])
        info[nm] = dict(path=f'{ITEMS}/{nm}.json', sha256=hashlib.sha256(s.encode()).hexdigest(), n=len(its), cells=cells)
        print(nm, json.dumps({c: {k: v for k, v in e.items() if k != 'timing_ids'} for c, e in cells.items()}), flush=True)
json.dump(info, open(f'{E}/results/items/r5_info.json', 'w'), indent=1)
