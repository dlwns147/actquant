# 11-27 (zero GPU) genome search (bo3/Qwen3-8B_elites_genome, outside the product of stage-1 sets) vs the plain-J product search: at each
# verdict budget the lowest J with memory <= b in each archive after the same number of evaluations; and the part composition of the genome
# pick (does leaving the space buy attention W, as the knapsack does?).
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('key = lambda')])
B = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
G = 'save/awq_table/bo3/Qwen3-8B_elites_genome'; it = max(int(os.path.basename(f)[5:-6]) for f in glob.glob(f'{G}/iter_*.stats'))
AG = json.load(open(f'{G}/iter_{it}.stats'))['archive']; AP = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']
n = len(AG); AP = AP[:n]                                        # same number of evaluations (append-only archives, seeds first in both)
def best(A, b):
    v = [(float(e[1]), e[0]) for e in A if mem(e[0]) <= b]; return min(v, key=lambda t: t[0]) if v else (np.nan, None)
KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))}
print(f'== genome archive round {it} ({n} evaluations) vs the plain-J product archive at its first {n} evaluations')
for i, b in enumerate(B):
    jg, ag = best(AG, b); jp, ap = best(AP, b)
    print(f'  {b}: J genome {jg:.4f} vs product {jp:.4f} (100 ln ratio {100 * np.log(jg / jp):+.1f}) | parts genome {" ".join(f"{x:.2f}" for x in parts(ag))} | product {" ".join(f"{x:.2f}" for x in parts(ap))} | knapsack {" ".join(f"{x:.2f}" for x in parts(KN[2 * i + 1]))}')
