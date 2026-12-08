# 12-02 follow-up of the json_kv part swap (attention W carries the 4.548 recall gap: lp -6.06 -> -1.74): split attention W into the SCORE
# channel (q_proj, k_proj) and the VALUE channel (v_proj, o_proj). Diagnosis only. EVR's premise is that the score channel matters.
import os, csv, json, copy, types, sys
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; cfg = json.load(open('config/qwen3.json'))['Qwen3-8B']
A = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/archs.csv'))}
K = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/archs.csv'))}
D = f'save/awq_table/2612020400_Qwen3-8B_{T}_jkqk'; os.makedirs(D, exist_ok=True)
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
rows = []
for part, names in (('qk', ('self_attn.q_proj', 'self_attn.k_proj')), ('vo', ('self_attn.v_proj', 'self_attn.o_proj'))):
    h = copy.deepcopy(A['0'])
    for n in names: h['q']['w'][n] = copy.deepcopy(K['1']['q']['w'][n])
    rows.append(dict(idx=len(rows), arch_json=json.dumps(h), budget='4.548', part=part, memory_gib='%.4f' % mem(h)))
with open(D + '/archs.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r['idx'], r['part'], r['memory_gib'])
