# 12-01 ICL CAUSAL CONTROLS (agreed in Codex R2 priority 3 + Codex RAW1 pair diagnostic; diagnosis only, never picks):
# per budget: knapsack with s0le MLP (reverse), s0le with ONE knapsack MLP projection (gate / up / down), s0le with knapsack attention W + MLP W.
import csv, json, copy, types, sys, os
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; cfg=json.load(open('config/qwen3.json'))['Qwen3-8B']
A={r['idx']:json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/archs.csv'))}
K={r['idx']:json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/archs.csv'))}
mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
D=f'save/awq_table/2612011600_Qwen3-8B_{T}_icctl'; os.makedirs(D,exist_ok=True); rows=[]
def add(B,part,h): rows.append(dict(idx=len(rows),arch_json=json.dumps(h),budget=B,part=part,memory_gib='%.4f'%mem(h)))
for b,kb,B in (('3','7','5.155'),('6','13','5.762')):
    s0,kn=A[b],K[kb]
    h=copy.deepcopy(kn)
    for n in h['q']['w']:
        if n.startswith('mlp'): h['q']['w'][n]=copy.deepcopy(s0['q']['w'][n])
    add(B,'rev_mlpW',h)
    for lin in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj'):
        h=copy.deepcopy(s0); h['q']['w'][lin]=copy.deepcopy(kn['q']['w'][lin]); add(B,'only_'+lin.split('.')[1].replace('_proj',''),h)
    h=copy.deepcopy(s0)
    for n in h['q']['w']: h['q']['w'][n]=copy.deepcopy(kn['q']['w'][n])
    add(B,'attW+mlpW',h)
with open(D+'/archs.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r['idx'],r['budget'],r['part'],r['memory_gib'])
