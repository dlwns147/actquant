"""Manifest per (model, task): templated prompt lengths, generation budget, exclusions (used by E-0087..E-0098), source-document ids, seeded disjoint
screen / judging split by document (judging >= 2x screen). Items (with prompts) -> /SSD/actquant_rloop/E-0099/items/<model>/<task>.json; ids -> results/probes/manifest.{json,md}."""
import collections, glob, json, os, random, re
import numpy as np
import tasks99 as T
from transformers import AutoTokenizer
X = T.X; OUT = '/SSD/actquant_rloop/E-0099/items'
MODELS = dict(dense=('/SSD/huggingface/Qwen/Qwen3-8B', 40960), hybrid=('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B', 262144))
LI_HI = dict(dense=40960, hybrid=65536)   # longest prompt + generation admitted for long-input cells
key = lambda t: ''.join(t.split())
# --- MATH exclusions
math = T.load('math'); used_txt, used_row = set(), set()
for r in open(f'{T.D}/math500_data/test.jsonl'): used_txt.add(key(json.loads(r)['problem']))
def walk(o):
    if isinstance(o, dict):
        for k in ('user', 'problem'):
            if isinstance(o.get(k), str): used_txt.add(key(o[k].replace(T.SUF, '')))
        if isinstance(o.get('id'), str) and re.fullmatch(r'math\|\d+', o['id']): used_row.add(int(o['id'].split('|')[1]))
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
nf = 0
for e in range(74, 99):
    for f in glob.glob(f'{X}/E-00{e}/results/**/*.json', recursive=True):
        if re.search('item|calib|pick|prompt', f[len(X):]) and os.path.getsize(f) < 3e7:
            try: walk(json.load(open(f))); nf += 1
            except Exception: pass
used_row |= set(json.load(open(f'{X}/E-0078/results/items.json'))['ids']) | {x['idx'] for x in json.load(open(f'{X}/E-0085/results/items/math.json'))}
u91 = json.load(open(f'{X}/E-0099/results/probes/used_e91.json'))
def used(t, x):
    if t == 'math': return int(x['id'].split('|')[1]) in used_row or key(x['problem']) in used_txt
    if t == 'html_2k': return x['id'].split('|', 1)[1] in u91['html_task_ids']
    if t == 'countdown_8k': return x['src_index'] in u91['countdown_8k_src_index']
    return False
man = dict(seed=T.SEED, math_exclusion_files=nf, math_used_rows=len(used_row), math_used_texts=len(used_txt), cells={})
cache = {}
for m, (path, limit) in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path); os.makedirs(f'{OUT}/{m}', exist_ok=True)
    for t in T.TASKS:
        if t == 'math': its = [dict(x) for x in math]
        elif t in T.RULER_TASKS: its = T.load(t, path, n_ruler=300)
        else:
            if t not in cache: cache[t] = T.load(t)
            its = [dict(x) for x in cache[t]]
        total = len(its); long_in = t in T.LONG_IN
        if t == 'lbv2': its = [x for x in its if x['chars'] < 8 * 65536]
        for x in its:
            x['n_in'] = len(tok(T.template(tok, x), add_special_tokens=False).input_ids)
            if x.get('cap') is None: x['cap'] = 32768
        nu = sum(used(t, x) for x in its)
        udocs = {x['doc'] for x in its if used(t, x)}
        el = [x for x in its if not used(t, x)]
        if long_in and t not in T.RULER_TASKS: el = [x for x in el if x['n_in'] >= 16384]
        over = sum(x['n_in'] + x['cap'] > (LI_HI[m] if long_in else limit) for x in el)
        el = [x for x in el if x['n_in'] + x['cap'] <= (LI_HI[m] if long_in else limit)]
        docs = collections.OrderedDict()
        for x in sorted(el, key=lambda x: x['id']): docs.setdefault(x['doc'], []).append(x)
        order = list(docs); random.Random(T.SEED).shuffle(order)
        want = min(200, len(el) // 3); n = 0
        for d in order:
            sp = 'screen' if n + len(docs[d]) <= want else 'judge'
            if sp == 'screen': n += len(docs[d])
            for k, x in enumerate(docs[d]): x['split'] = sp; x['doc_used_before'] = d in udocs; x['order'] = order.index(d) * 1000 + k
        el.sort(key=lambda x: x['order'])
        for i, x in enumerate(el): x['idx'] = i
        json.dump(el, open(f'{OUT}/{m}/{t}.json', 'w'))
        v = np.array([x['n_in'] for x in el] or [0]); c = collections.Counter(x['split'] for x in el)
        man['cells'][f'{m}|{t}'] = dict(total=total, used_before=nu, over_context=over, eligible=len(el), docs=len(docs), screen=c['screen'], judge=c['judge'], screen_docs=len({x['doc'] for x in el if x['split'] == 'screen'}),
            judge_docs=len({x['doc'] for x in el if x['split'] == 'judge'}), eligible_from_used_docs=sum(x['doc_used_before'] for x in el), in_min=int(v.min()), in_med=int(np.median(v)), in_max=int(v.max()),
            ge32k=int((v >= 32768).sum()), cap=sorted({x['cap'] for x in el}), think=sorted({x['think'] for x in el}), limit=LI_HI[m] if long_in else limit,
            items=[dict(id=x['id'], doc=x['doc'], split=x['split'], n_in=x['n_in']) for x in el])
        print(m, t, {k: v for k, v in man['cells'][f'{m}|{t}'].items() if k != 'items'}, flush=True)
json.dump(man, open(f'{X}/E-0099/results/probes/manifest.json', 'w'))
with open(f'{X}/E-0099/results/probes/manifest.md', 'w') as f:
    f.write(f'# E-0099 manifest (seed {T.SEED}; MATH exclusions from {nf} item files: {len(used_row)} rows, {len(used_txt)} texts)\n\n')
    cols = ['total', 'used_before', 'over_context', 'eligible', 'docs', 'screen', 'judge', 'in_min', 'in_med', 'in_max', 'ge32k', 'cap', 'think', 'limit', 'eligible_from_used_docs']
    f.write('| model | task | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 2) + '\n')
    for k, c in man['cells'].items(): f.write('| ' + ' | '.join(k.split('|') + [str(c[x]) for x in cols]) + ' |\n')
