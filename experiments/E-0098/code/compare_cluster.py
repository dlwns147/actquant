#!/usr/bin/env python3
"""Cluster smoke vs gs15 smoke: A0 generations (tokens, margins, logprobs, entropies per item) and stage-3s dNLL per key. Writes results/smoke/cluster_vs_gs15.json."""
import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
J = lambda p: [json.loads(l) for l in open(p)]
out = {}
ref = {r['id']: r for r in J('results/smoke/gs15_ref/A0_w4fp.jsonl')}
sref = {r['key']: r['dnll'] for r in J('results/freeze_s_smoke16/state_scores.jsonl')}
for t in ('rtx', 'hp'):
    gen = []
    for r in J(f'results/smoke/slurm_{t}/A0_w4fp.jsonl'):
        g = ref[r['id']]; a, b = g['gen_ids'], r['gen_ids']
        d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        n = len(a) if d is None else d + 1          # up to and including the first differing step (same prefix)
        e = dict(id=r['id'], level=r['level'], n_gs15=len(a), n_here=len(b), hit_cap=[g['hit_cap'], r['hit_cap']], first_diff=d)
        for k in ('margins', 'lps', 'ents'): e['max_abs_d_' + k] = max(abs(x - y) for x, y in zip(g[k][:n], r[k][:n]))
        if d is not None: e.update(gs15_margin_at_diff=g['margins'][d], here_margin_at_diff=r['margins'][d])
        gen.append(e)
    here = {r['key']: r['dnll'] for r in J(f'results/smoke/slurm_{t}/s16/state_scores.jsonl')}
    keys = [dict(key=k, gs15=sref[k], here=v, diff=v - sref[k]) for k, v in here.items() if k in sref]
    out[t] = dict(gen=gen, s=keys, s_keys_here=len(here), s_keys_gs15=len(sref), s_shared=len(keys), s_bitwise=sum(k['diff'] == 0 for k in keys))
json.dump(out, open('results/smoke/cluster_vs_gs15.json', 'w'), indent=1)
for t, v in out.items():
    print(t, 'shared', v['s_shared'], 'of gs15', v['s_keys_gs15'], 'here', v['s_keys_here'], 'bitwise', v['s_bitwise'])
    for g in v['gen']: print('  ', g)
    for k in v['s']: print('   %-55s %.8f %.8f %+.2e' % (k['key'], k['gs15'], k['here'], k['diff']))

# packed-KV generation paths (pick, pg) on RTXPro6000 vs (a) E-0097's gs15 smoke of the same command (B 2, cap 256) and (b) the first 256 tokens of its finished rows (B 192)
rows = {}
for ref_name, suf in (('gs15_smoke_B2', '_smoke7'), ('gs15_full_rows_B192', '_2items')):
    for n in ('Tc_4_knap_long', 'Tc_6_progressive'):
        g = {r['id']: r for r in J(f'results/smoke/gs15_ref/{n}{suf}.jsonl')}
        for r in J(f'results/smoke/slurm_rtx_rows/{n}.jsonl'):
            x = g[r['id']]; m = r['n_tokens']
            d = next((i for i, (a, b) in enumerate(zip(x['gen_ids'], r['gen_ids'])) if a != b), None); k_ = m if d is None else d + 1
            e = dict(id=r['id'], level=r['level'], n=m, B_ref=x['B'], B_here=r['B'], first_diff=d)
            for k in ('margins', 'lps', 'ents'): e['max_abs_d_' + k] = max(abs(a - b) for a, b in zip(x[k][:k_], r[k][:k_]))
            if d is not None: e.update(ref_margin_at_diff=x['margins'][d], here_margin_at_diff=r['margins'][d])
            rows.setdefault(ref_name + '/' + n, []).append(e); print('R', ref_name, n, e)
out['rows_rtx'] = rows; json.dump(out, open('results/smoke/cluster_vs_gs15.json', 'w'), indent=1)
