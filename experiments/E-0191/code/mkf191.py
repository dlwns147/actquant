"""mkf191.py: step 5 free-run specs, 200 non-benchmark prompts of E-0190 specs/d*, seeds 0 and 1. fGH / fGD exact state (EE rows) for add-HX1017 / add-DB7; fHT / fDT deployed rows (RSR / DBR) for trim. fs_add, fs_trim: 6 prompts x 96 tokens"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
for a, s in dict(GH='EE', GD='EE', HT='RSR', DT='DBR').items():
    for k in (0, 1):
        S = json.load(open(D + f'E-0190/specs/d{s}_{k}.json')); S['rows'] = [dict(r, rid=r['rid'].replace(f'_{s}_', f'_{a}_'), meta=dict(r['meta'], arm=a)) for r in S['rows']]; assert len(S['rows']) == 200; json.dump(S, open(D + f'E-0191/specs/f{a}_{k}.json', 'w'))
        if k == 0 and a in ('GH', 'HT'): json.dump(dict(S, rows=[dict(r, n_end=96) for r in S['rows'][:6]]), open(D + f"E-0191/specs/fs_{'add' if a == 'GH' else 'trim'}.json", 'w'))
