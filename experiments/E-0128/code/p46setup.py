"""E-0128 p46 setup (gs15 container, cwd E-0128): p46/addr with whole-plan cells (runs.json) for the additivity check; kv unit cell list p46/kvcells.txt."""
import json, os, shutil
os.makedirs('p46/addr', exist_ok=True)
X = '/SSD/actquant_rloop/E-0128'
def cp(src, dst=None):
    dst = dst or os.path.basename(src); shutil.copy(src, f'p46/addr/{dst}'); return dst
k3 = json.load(open('p29/addr/kv_DG82.json'))['W']; assert all(x == 3 for l in k3 for h in l for x in h)
cp('p29/addr/kv_DG82.json', 'kv_K3.json')
R = {}
def add(tag, kv, s32src, sb):
    if s32src is None: R[tag] = dict(kvplan=kv, state='fp32', s32=None, state_bytes=None, f2=0, f3=0, idx=tag, cost=None, L_used=None, ledger_ok=True)
    else: R[tag] = dict(kvplan=kv, state='W46' + tag.replace('_', ''), s32=cp(s32src, f'plan_{tag}.pt'), state_bytes=sb, f2=0, f3=0, idx=tag, cost=None, L_used=None, ledger_ok=True)
add('W_K3FP', 'kv_K3.json', None, None)
add('W_DG82', 'kv_K3.json', f'{X}/p27/plan_DG82.pt', 9078880)
add('W_D93', 'kv_K3.json', f'{X}/p12/plans/plan_K3D93.pt', 20004192)
add('W_D82', 'kv_K3.json', f'{X}/p12/plans/plan_K3D82.pt', 9084000)
cp(f'{X}/p24/plans_w16b/kv_JOINT72.json', 'kv_JW72.json'); add('W_JW72', 'kv_JW72.json', f'{X}/p24/plans_w16b/plan_JOINT72.pt', 9158752)
cp(f'{X}/p27/kv_JG72.json', 'kv_JG72.json'); add('W_JG72', 'kv_JG72.json', f'{X}/p27/plan_JG72.pt', 9156704)
json.dump(R, open('p46/addr/runs.json', 'w'), indent=1)
U = json.load(open('p9/uplans/units.json'))
kv = [t for t in U if t.startswith('U_kv_')]; assert len(kv) == 48
open('p46/kvcells.txt', 'w').write('\n'.join(kv) + '\n'); print(list(R), len(kv))
