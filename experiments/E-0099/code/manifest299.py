"""E-0099 exec_2: rebuild the lcb (v6 + v5, split by contest) and zebra (4x4-6x6) cells and add the HELMET cells to manifest.{json,md}; same split rule and seed as manifest99. CPU job, cwd = E-0099."""
import collections, json, os, random
import numpy as np
import tasks99 as T
from transformers import AutoTokenizer
P = os.getcwd() + '/results/probes'; OUT = '/SSD/actquant_rloop/E-0099/items'
MODELS = dict(dense=('/SSD/huggingface/Qwen/Qwen3-8B', 40960), hybrid=('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B', 262144))
man = json.load(open(f'{P}/manifest.json')); he = json.load(open(f'{P}/helmet.json'))
probe = {x['id'] for m in MODELS for f in ('fp',) for fn in [f'{P}/thr/{m}_{f}.jsonl'] if os.path.exists(fn) for x in map(json.loads, open(fn))}
facts = {}
def split(el):
    docs = collections.OrderedDict()
    for x in sorted(el, key=lambda x: x['id']): docs.setdefault(x['doc'], []).append(x)
    order = list(docs); random.Random(T.SEED).shuffle(order); pos = {d: i for i, d in enumerate(order)}
    want = min(200, len(el) // 3); n = 0
    for d in order:
        sp = 'screen' if n + len(docs[d]) <= want else 'judge'
        if sp == 'screen': n += len(docs[d])
        for k, x in enumerate(docs[d]): x['split'] = sp; x['order'] = pos[d] * 1000 + k
    el.sort(key=lambda x: x['order'])
    for i, x in enumerate(el): x['idx'] = i
    return docs
raw = {t: T.load(t) for t in ('lcb', 'zebra')}
assert len({x['id'] for x in raw['lcb']}) == len(raw['lcb']), 'v5 and v6 overlap'
for v, lab in ((6, 'v6'), (5, 'v5')):
    d = sorted(json.loads(l)['contest_date'][:10] for l in open(f'{T.D}/livecodebench_data/test{v}.jsonl'))
    facts[f'lcb_{lab}'] = dict(n=len(d), first=d[0], last=d[-1])
facts['zebra_by_size'] = dict(sorted(collections.Counter(x['meta']['size'] for x in raw['zebra']).items()))
facts['zebra_gold'] = {k: float(np.mean([T.zebra_score(json.dumps(dict(solution={f'House {i + 1}': {c: r[j] for j, c in enumerate(x['gold']['header']) if j} for i, r in enumerate(x['gold']['rows'])})) if k == 'gold' else '', x['gold'])['value']
                        for x in raw['zebra'] if x['meta']['size'].startswith('4')][:20])) for k in ('gold', 'empty')}
for m, (path, limit) in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path)
    for t in ['lcb', 'zebra'] + [k.split('|')[1] for k in he['cells'] if k.startswith(m + '|')]:
        if t.startswith('he_'): el = json.load(open(f'{OUT}/{m}/{t}.json')); total = len(el); over = 0
        else:
            its = [dict(x) for x in raw[t]]; total = len(its)
            for x in its: x['n_in'] = len(tok(T.template(tok, x), add_special_tokens=False).input_ids); x['cap'] = 32768
            el = [x for x in its if x['n_in'] + x['cap'] <= limit]; over = total - len(el)
        docs = split(el); json.dump(el, open(f'{OUT}/{m}/{t}.json', 'w'))
        v = np.array([x['n_in'] for x in el]); c = collections.Counter(x['split'] for x in el)
        man['cells'][f'{m}|{t}'] = dict(total=total, used_before=0, over_context=over, eligible=len(el), docs=len(docs), screen=c['screen'], judge=c['judge'], screen_docs=len({x['doc'] for x in el if x['split'] == 'screen'}),
            judge_docs=len({x['doc'] for x in el if x['split'] == 'judge'}), eligible_from_used_docs=0, in_min=int(v.min()), in_med=int(np.median(v)), in_max=int(v.max()), ge32k=int((v >= 32768).sum()),
            cap=sorted({x['cap'] for x in el}), think=sorted({x['think'] for x in el}), limit=32768 if t.startswith('he_') else limit, probe_in_judge=sum(x['id'] in probe and x['split'] == 'judge' for x in el),
            items=[dict(id=x['id'], doc=x['doc'], split=x['split'], n_in=x['n_in']) for x in el])
        print(m, t, {k: v for k, v in man['cells'][f'{m}|{t}'].items() if k != 'items'}, flush=True)
man['exec_2'] = facts; print(facts)
json.dump(man, open(f'{P}/manifest.json', 'w'))
cols = ['total', 'used_before', 'over_context', 'eligible', 'docs', 'screen', 'judge', 'in_min', 'in_med', 'in_max', 'ge32k', 'cap', 'think', 'limit', 'eligible_from_used_docs']
with open(f'{P}/manifest.md', 'w') as f:
    f.write(f'# E-0099 manifest (seed {T.SEED}; exec_2 rebuilt lcb and zebra, added he_*; html_2k dropped by D-068)\n\n{json.dumps(facts)}\n\n| model | task | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 2) + '\n')
    for k, c in man['cells'].items(): f.write('| ' + ' | '.join(k.split('|') + [str(c[x]) for x in cols]) + ' |\n')
