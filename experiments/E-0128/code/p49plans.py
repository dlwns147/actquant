"""E-0128 p49 stage B setup (container, cwd E-0128; after mkp49 -> p49/plans_j and conv -> p49/conv): p49/addr (runs.json for whole-plan cells S72/S82/S93) + p12/accjobs.txt lines P49S72/S82/S93 (seeds 6-9) and, if S82 differs from AQJ82s, P49S82s10 (seeds 10-13).
usage: python3 code/p49plans.py"""
import json, os, shutil, numpy as np
X = '/SSD/actquant_rloop/E-0128'; os.makedirs('p49/addr', exist_ok=True)
c = json.load(open('p49/plans_j/check46.json'))['res']; R = {}; lines = []
for t in ('72', '82', '93'):
    tag = f'S{t}'; sb = c[tag]['state_bytes']; shutil.copy(f'p49/plans_j/kv_{tag}.json', f'p49/addr/kv_{tag}.json'); shutil.copy(f'p49/conv/plan_{tag}.pt', f'p49/addr/plan_{tag}.pt')
    R['W_' + tag] = dict(kvplan=f'kv_{tag}.json', state='W49' + tag, s32=f'plan_{tag}.pt', state_bytes=sb, f2=0, f3=0, idx='W_' + tag, cost=None, L_used=None, ledger_ok=True)
    lines.append(f"P49{tag}|M|{X}/p49/plans_j/kv_{tag}.json {tag} {X}/p49/conv/plan_{tag}.pt {sb}|6,7,8,9")
b47 = np.load('p47/plans_j/bits_AQJ82.npy'); b49 = np.load('p49/plans_j/bits_S82.npy'); w47 = json.load(open('p47/plans_j/kv_AQJ82.json'))['W']; w49 = json.load(open('p49/plans_j/kv_S82.json'))['W']
diff = dict(heads_differ=int((b47 != b49).sum()), kv_differ=bool(w47 != w49)); json.dump(diff, open('p49/diff_S82_vs_AQJ82s.json', 'w')); print('S82 vs AQJ82s', diff)
if diff['heads_differ'] or diff['kv_differ']:
    sb = c['S82']['state_bytes']; lines.append(f"P49S82s10|M|{X}/p49/plans_j/kv_S82.json S82 {X}/p49/conv/plan_S82.pt {sb}|10,11,12,13")
json.dump(R, open('p49/addr/runs.json', 'w'), indent=1)
open('p12/accjobs.txt', 'a').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
