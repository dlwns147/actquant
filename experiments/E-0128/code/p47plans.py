"""E-0128 p47 stage B setup (container, cwd E-0128; after plans built + conv): p47/addr (whole-plan cells runs.json: DG82 + AQ82s + AQJ72s/82s/93s) and p12/accjobs.txt lines P47<tag>.
usage: python3 code/p47plans.py"""
import json, os, shutil
X = '/SSD/actquant_rloop/E-0128'; os.makedirs('p47/addr', exist_ok=True)
c44 = json.load(open('p47/plans_s/check44.json'))['AQ']; c46 = json.load(open('p47/plans_j/check46.json'))['res']
shutil.copy('p46/addr/kv_K3.json', 'p47/addr/kv_K3.json'); shutil.copy('p46/addr/plan_W_DG82.pt', 'p47/addr/plan_W_DG82.pt')
R = {}; lines = []
def add(tag, kvj, plan, sb):
    R['W_' + tag] = dict(kvplan=kvj, state='W47' + tag, s32=os.path.basename(plan), state_bytes=sb, f2=0, f3=0, idx='W_' + tag, cost=None, L_used=None, ledger_ok=True)
    if plan != 'p47/addr/' + os.path.basename(plan): shutil.copy(plan, 'p47/addr/' + os.path.basename(plan))
R['W_DG82'] = dict(kvplan='kv_K3.json', state='W47DG82', s32='plan_W_DG82.pt', state_bytes=9078880, f2=0, f3=0, idx='W_DG82', cost=None, L_used=None, ledger_ok=True)
shutil.copy('p47/plans_s/kv_AQ.json', 'p47/addr/kv_AQ82s.json'); add('AQ82s', 'kv_AQ82s.json', f'p47/conv/plan_AQ82s.pt', c44['state_bytes'])
lines.append(f"P47AQ82s|J|K3 AQ82s {X}/p47/conv/plan_AQ82s.pt {c44['state_bytes']} -|6,7,8,9")
for t in ('72', '82', '93'):
    sb = c46['AQJ' + t]['state_bytes']; shutil.copy(f'p47/plans_j/kv_AQJ{t}.json', f'p47/addr/kv_AQJ{t}s.json'); add(f'AQJ{t}s', f'kv_AQJ{t}s.json', f'p47/conv/plan_AQJ{t}s.pt', sb)
    lines.append(f"P47AQJ{t}s|M|{X}/p47/plans_j/kv_AQJ{t}.json AQJ{t}s {X}/p47/conv/plan_AQJ{t}s.pt {sb}|6,7,8,9")
json.dump(R, open('p47/addr/runs.json', 'w'), indent=1)
open('p12/accjobs.txt', 'a').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
