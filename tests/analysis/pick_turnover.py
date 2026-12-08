# 11-24 (user: "why 250 rounds?"): convergence of the FINALS, not of the search value - per round r >= 200, the J_r-rule pick per
# budget (lowest J_r with memory at 16K <= b, prior_select rule) from the archive as it stood after round r (append-only archive:
# round r = the first n_archive[r] entries, utils/stats_io.read_round). Prints, per arm, how many of the 10 budget picks differ
# from the round-200 pick and from the previous round's pick. A run whose picks still change at its last round has not converged.
# Usage: M=<m> python3 tests/analysis/pick_turnover.py
import os, sys, json, csv, types
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; P = PriceAdj(f'tests/analysis/jr_rates_nv_{m}.json')
ni = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
B = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
key = lambda a: json.dumps(a, sort_keys=True)
for run in ('jctl', 'nv8'):
    D = f'save/awq_table/bo3/{m}_eps_moo4_keep_{run}'; H = json.load(open(D + '/iter_history.json'))
    last = max(int(f[5:-6]) for f in os.listdir(D) if f.startswith('iter_') and f.endswith('.stats'))
    A = json.load(open(f'{D}/iter_{last}.stats'))['archive']
    jr = run == 'nv8'                                    # nv8 values are J_r (fixed run: value_adj), jctl values are J
    V = [(key(e[0]), float(e[1]) if jr else float(e[1]) + P(e[0]), ni(e[0])) for e in A]
    def picks(n):
        out = []
        for b in B:
            c = [v for v in V[:n] if v[2] <= b]; out.append(min(c, key=lambda x: x[1])[0])
        return out
    rs = [r for r in sorted(map(int, H)) if 200 <= r <= last]; n200 = len(json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive'])   # NOT H['200']: a finished run rewrites round 200's history entry with the full archive
    p0 = picks(n200); prev = p0; line = []
    for r in rs[1:]:
        p = picks(H[str(r)]['n_archive']); line.append(f'{r}:{sum(a != b for a, b in zip(p, p0))}/{sum(a != b for a, b in zip(p, prev))}'); prev = p
    print(f'{m} {run} (rounds 200-{last}; changed vs round 200 / vs previous round):'); print('  ' + ' '.join(line))
