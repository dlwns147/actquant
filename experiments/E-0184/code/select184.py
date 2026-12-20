"""E-0184 Exp 1 history panel (frozen before any branch is run; outcome of branches unknown). Source: E-0176 scored rows (a1 = DB7/K3, a2 = fp32-state/K3), same (item, seed) pairs.
Strata (per task math / zebra, random draw with numpy seed 184 among eligible rows, eligibility needs the event >= 1792 tokens so points are distinct):
  QL 6: a1 capped with a repeated 64-gram (onset >= 1792) and a2 correct on the same (item, seed)       points 1, 1024, onset-512, onset+256
  QO 6: a1 capped, no </think>, no repeated 64-gram, a2 correct                                            points 1, 1024, + the paired QL row's onset-512 / onset+256 (length-matched)
  QF 4: a1 correct (finished), </think> at te >= 1792                                                      points 1, 1024, te-512, te-64
  FH 8: a2 correct with te >= 1792 on (item, seed) pairs where a1 capped, drawn from the QL + QO pairs first  points 1, 1024, te-512, te-64
Full-cap subset (review point 3, prespecified): histories with panel index % 4 == 0.
usage: select184.py OUT.json"""
import json, sys, numpy as np
from transformers import AutoTokenizer
R = '/SSD/actquant_rloop/E-0176'
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); TE = tok.convert_tokens_to_ids('</think>')
sc = {}
for l in open(f'{R}/results/scored176.jsonl'):
    r = json.loads(l)
    if r['arm'] in ('a1', 'a2'): sc[(r['arm'], r['task'], r['id'], r['seed'])] = dict(value=r['value'], hit_cap=r['hit_cap'], think_closed=r['think_closed'], rep_onset=r['rep_onset'], n_gen=r['n_gen'])
gen = {}
for arm in ('a1', 'a2'):
    for task in ('math', 'zebra'):
        for s in (1, 2):
            for l in open(f'{R}/out/{arm}_{task}_s{s}.jsonl'):
                r = json.loads(l); gen[(arm, task, r['id'], r['seed'])] = r
panel = {t: {x['id']: x for x in json.load(open(f'{R}/lock/panel_{t}176.json'))} for t in ('math', 'zebra')}
rng = np.random.default_rng(184); out = []


def te_of(g):
    return g.index(TE) if TE in g else None


for task in ('math', 'zebra'):
    keys = sorted(k for k in sc if k[0] == 'a1' and k[1] == task)
    def pair(k): return sc.get(('a2',) + k[1:])
    QL = [k for k in keys if sc[k]['hit_cap'] and sc[k]['rep_onset'] is not None and sc[k]['rep_onset'] >= 1792 and pair(k) and pair(k)['value'] > 0]
    QO = [k for k in keys if sc[k]['hit_cap'] and not sc[k]['think_closed'] and sc[k]['rep_onset'] is None and pair(k) and pair(k)['value'] > 0]
    QF = [k for k in keys if sc[k]['value'] > 0 and (te_of(gen[k]['gen_ids']) or 0) >= 1792]
    ql = [QL[i] for i in rng.choice(len(QL), 6, replace=False)]; qo = [QO[i] for i in rng.choice(len(QO), 6, replace=False)]; qf = [QF[i] for i in rng.choice(len(QF), 4, replace=False)]
    print(task, 'eligible QL', len(QL), 'QO', len(QO), 'QF', len(QF), flush=True)
    onsets = sorted(sc[k]['rep_onset'] for k in ql)
    for st, ks in (('QL', ql), ('QO', qo), ('QF', qf)):
        for i, k in enumerate(ks):
            g = gen[k]['gen_ids']
            if st == 'QL': o = sc[k]['rep_onset']; pts = [1, 1024, o - 512, o + 256]
            elif st == 'QO': o = onsets[i]; pts = [1, 1024, o - 512, o + 256]
            else: te = te_of(g); pts = [1, 1024, te - 512, te - 64]
            out.append(dict(stratum=st, arm='a1', task=task, id=k[2], seed=k[3], points=pts, event=o if st != 'QF' else te))
    cand = [('a2',) + k[1:] for k in ql + qo if (te_of(gen[('a2',) + k[1:]]['gen_ids']) or 0) >= 1792]
    if len(cand) < 8:
        extra = [('a2',) + k[1:] for k in keys if sc[k]['hit_cap'] and pair(k) and pair(k)['value'] > 0 and ('a2',) + k[1:] not in cand and (te_of(gen[('a2',) + k[1:]]['gen_ids']) or 0) >= 1792]
        cand += [extra[i] for i in rng.choice(len(extra), 8 - len(cand), replace=False)]
    fh = [cand[i] for i in rng.choice(len(cand), 8, replace=False)]
    for k in fh:
        te = te_of(gen[k]['gen_ids']); out.append(dict(stratum='FH', arm='a2', task=task, id=k[2], seed=k[3], points=[1, 1024, te - 512, te - 64], event=te))
for i, h in enumerate(out):
    k = (h['arm'], h['task'], h['id'], h['seed']); r = gen[k]; x = panel[h['task']][h['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == r['prompt_len'], (k, len(ids), r['prompt_len'])
    h.update(hid=f'h{i:02d}', fullcap=(i % 4 == 0), prompt_ids=ids, hist=r['gen_ids'], hit_cap=r['hit_cap'], n_gen=r['n_gen'], gold=r.get('gold'), idx=r['idx'], seed_orig=r['seed'] + int(r['idx']),
             score=sc[k], pair_score=sc[('a2' if h['arm'] == 'a1' else 'a1',) + k[1:]])
    assert all(0 < p < len(r['gen_ids']) for p in h['points']), (k, h['points'], len(r['gen_ids']))
json.dump(out, open(sys.argv[1], 'w'))
import collections; print(collections.Counter((h['task'], h['stratum']) for h in out), 'fullcap', sum(h['fullcap'] for h in out))
