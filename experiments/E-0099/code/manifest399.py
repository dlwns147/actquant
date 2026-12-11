"""E-0099 exec_3 (review_2 blocking): LongBench v2 two-call eligibility BEFORE the document split. Per model: call 1 = official 0shot_cot prompt (+ 1,024 reasoning tokens),
call 2 = official 0shot_cot_ans prompt (question + choices + a 1,024-token reasoning, document omitted) + 128 answer tokens; each call must fit the context limit
(dense 40,960; hybrid 65,536). headroom = limit - max(n1 + 1024, n2 + 1024 + 128). Re-draws the lbv2 screen / judge split by document (seed 99099, same rule as
manifest99: screen = documents until 1/3 of the eligible items (<= 200), judge = the rest, so judge >= 2x screen) and rewrites only the lbv2 rows of manifest.{json,md}. CPU job, cwd = E-0099."""
import collections, json, os, random
import numpy as np
import tasks99 as T
from transformers import AutoTokenizer
P = os.getcwd() + '/results/probes'; OUT = '/SSD/actquant_rloop/E-0099/items'
MODELS = dict(dense=('/SSD/huggingface/Qwen/Qwen3-8B', 40960), hybrid=('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B', 65536))
A100_KV4_TMAX = 33280   # measured dense KV4 fit on A100-80GB at 32 rows (exec_2); H200 fit not yet measured
man = json.load(open(f'{P}/manifest.json')); raw = T.load('lbv2'); facts = {}
for m, (path, L) in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path); old = man['cells'][f'{m}|lbv2']
    its = [dict(x) for x in raw if x['chars'] < 8 * 65536]; total = len(raw)
    cot = ' the' * 1024; assert len(tok(cot, add_special_tokens=False).input_ids) == 1024
    for x in its:
        x['n_in'] = len(tok(T.template(tok, x), add_special_tokens=False).input_ids)
        a = T.lb_answer_prompt(x, cot); x['n2'] = len(tok(T.template(tok, a), add_special_tokens=False).input_ids)   # includes the 1,024-token reasoning
        x['cap'] = 1024; x['cap2'] = 128
        x['headroom'] = L - max(x['n_in'] + x['cap'], x['n2'] + x['cap2']); x['headroom1'] = L - x['n_in'] - x['cap']; x['headroom2'] = L - x['n2'] - x['cap2']
    long_ = [x for x in its if x['n_in'] >= 16384]
    el = [x for x in long_ if x['headroom'] >= 0]
    single = sum(x['n_in'] + 1024 + 128 <= L for x in long_)   # reviewer's single-sequence arithmetic (n1 + 1,152), side column only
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
    json.dump(el, open(f'{OUT}/{m}/lbv2.json', 'w'))
    v = np.array([x['n_in'] for x in el]); c = collections.Counter(x['split'] for x in el); hr = np.array([x['headroom'] for x in el])
    sd = lambda s: len({x['doc'] for x in el if x['split'] == s})
    cell = dict(total=total, used_before=0, over_context=len(long_) - len(el), eligible=len(el), docs=len(docs), screen=c['screen'], judge=c['judge'], screen_docs=sd('screen'), judge_docs=sd('judge'),
        eligible_from_used_docs=0, in_min=int(v.min()), in_med=int(np.median(v)), in_max=int(v.max()), ge32k=int((v >= 32768).sum()), cap=[1024, 128], think=[False], limit=L,
        two_call=dict(n_ge16k=len(long_), old_eligible=old['eligible'], old_screen=old['screen'], old_judge=old['judge'], eligible_single_sequence_n1_plus_1152=single,
            min_headroom=int(hr.min()), min_headroom_call1=int(min(x['headroom1'] for x in el)), min_headroom_call2=int(min(x['headroom2'] for x in el)), n2_max=int(max(x['n2'] for x in el)),
            old_ids_dropped=sorted(set(i['id'] for i in old['items']) - {x['id'] for x in el}), new_ids_added=sorted({x['id'] for x in el} - set(i['id'] for i in old['items'])),
            fits_a100_kv4_tmax_33280=sum(x['n_in'] + 1024 <= A100_KV4_TMAX for x in el), screen_fits_a100_kv4=sum(x['n_in'] + 1024 <= A100_KV4_TMAX for x in el if x['split'] == 'screen'),
            judge_ratio=round(c['judge'] / max(1, c['screen']), 2), verified_min_headroom_nonneg=bool(hr.min() >= 0)),
        items=[dict(id=x['id'], doc=x['doc'], split=x['split'], n_in=x['n_in'], n2=x['n2'], headroom=x['headroom']) for x in el])
    man['cells'][f'{m}|lbv2'] = cell; facts[m] = {k: v for k, v in cell.items() if k != 'items'}; print(m, json.dumps(facts[m]), flush=True)
man['exec_3_lbv2'] = dict(rule='two-call: each call fits limit; headroom=limit-max(n1+1024,n2+1024+128); split redrawn after eligibility, seed 99099', note='only lbv2 rows rewritten')
json.dump(man, open(f'{P}/manifest.json', 'w'))
cols = ['total', 'used_before', 'over_context', 'eligible', 'docs', 'screen', 'judge', 'in_min', 'in_med', 'in_max', 'ge32k', 'cap', 'think', 'limit', 'eligible_from_used_docs']
txt = open(f'{P}/manifest.md').read().split('\n'); out = []
for l in txt:
    if l.startswith('| dense | lbv2 |') or l.startswith('| hybrid | lbv2 |'):
        k = l.split('|')[1].strip(); l = '| ' + ' | '.join([k, 'lbv2'] + [str(man['cells'][f'{k}|lbv2'][x]) for x in cols]) + ' |'
    out.append(l)
out.append('\nexec_3 (review_2): lbv2 rows rewritten with the two-call rule; details per model:\n')
for m, f in facts.items(): out.append(f'- {m}: ' + json.dumps(f['two_call']) + f" screen_docs={f['screen_docs']} judge_docs={f['judge_docs']}")
open(f'{P}/manifest.md', 'w').write('\n'.join(out) + '\n')
