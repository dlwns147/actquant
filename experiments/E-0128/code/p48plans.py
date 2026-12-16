"""E-0128 p48 setup (container, cwd E-0128; after p48/conv plan_A72f3.pt, plan_A93f3.pt): p48/addr (whole-plan cells runs.json: JG72 D93 G82 DW82 X72kv X72st A72f3 A93f3) + p12/accjobs.txt lines P48X72kv P48X72st P48A72f3 P48A93f3 (seeds 6-9).
usage: python3 code/p48plans.py"""
import json, os, shutil
X = '/SSD/actquant_rloop/E-0128'; A = 'p48/addr'; os.makedirs(A, exist_ok=True)
F = json.load(open('p48/plans_f3/check46.json'))['res']
R = {}; lines = []
def add(tag, kvsrc, s32src, sb, acc=False):
    kv = f'kv_{tag}.json'; pl = f'plan_{tag}.pt'; shutil.copy(kvsrc, f'{A}/{kv}'); shutil.copy(s32src, f'{A}/{pl}')
    R['W_' + tag] = dict(kvplan=kv, state='W48' + tag, s32=pl, state_bytes=sb, f2=0, f3=0, idx='W_' + tag, cost=None, L_used=None, ledger_ok=True)
    if acc: lines.append(f"P48{tag}|M|{X}/{A}/{kv} {tag} {X}/{A}/{pl} {sb}|6,7,8,9")
K3 = 'p46/addr/kv_K3.json'
add('JG72', 'p27/kv_JG72.json', 'p27/plan_JG72.pt', 9156704)
add('D93', K3, 'p12/plans/plan_K3D93.pt', 20004192)
add('G82', K3, '/SSD/actquant_rloop/E-0136/plans/plan_G9.pt', 9088096)
add('DW82', K3, 'p24/plans_w16/plan_K3D82.pt', 9078880)
add('X72kv', 'p47/plans_j/kv_AQJ72.json', 'p27/plan_JG72.pt', 9156704, True)
add('X72st', 'p27/kv_JG72.json', 'p47/conv/plan_AQJ72s.pt', 9158752, True)
add('A72f3', 'p48/plans_f3/kv_F3_80.json', 'p48/conv/plan_A72f3.pt', F['F3_80']['state_bytes'], True)
add('A93f3', 'p48/plans_f3/kv_F3_93.json', 'p48/conv/plan_A93f3.pt', F['F3_93']['state_bytes'], True)
json.dump(R, open(f'{A}/runs.json', 'w'), indent=1)
open('p12/accjobs.txt', 'a').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
