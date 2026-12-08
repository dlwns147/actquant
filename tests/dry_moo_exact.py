"""GPU dry run (2026-10-15): elite_search --acq hvi --hvi_model segp --hvi_select moo --hvi_pool exact, 2 rounds, fake evaluator
(seed values for seed configs, noise around the seed median otherwise) -- measures the exact predicted-front size and the
time per round in 4-D (argv[2] = 4d / 3d). python tests/dry_moo_exact.py <model> <4d|3d>"""
import sys, json, os, argparse, time, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests')
import elite_search as E
from tests.dbs_search import load
from utils.func import get_net_info
m = sys.argv[1] if len(sys.argv) > 1 else 'Llama-3.1-8B-Instruct'; sp_ = sys.argv[2] if len(sys.argv) > 2 else '4d'
a0 = json.load(open(f'save/awq_table/bo3/{m}_eps_ccr/iter_1.stats'))['elite_search']
a = argparse.Namespace(**a0); a.acq = 'hvi'; a.hvi_space = sp_; a.hvi_model = 'segp'; a.hvi_select = sys.argv[3] if len(sys.argv) > 3 else 'moo'; a.hvi_pool = 'exact'
a.hvi_margin = 'none'; a.rounds = 2; a.resume = False
a.seed_stats = [f'save/awq_table/rescored/{m}_seed_ent/iter_0.stats']
a.out = f'save/awq_table/bo3/dry_mooexact_{m[:5]}_{sp_}_{a.hvi_select}'; os.makedirs(a.out, exist_ok=True)
config = json.load(open(a.config))[m]; gs = {'w': 128, 'k': 128, 'v': 128}
comp = lambda ar: (lambda ni: (ni['wbits'], ni['eff_kvbits']))(get_net_info(ar, config, gs))
meas = {}; proto = None
for sp in a.seed_stats:
    s, U = load(sp); proto = proto or s['protocol']
    for e in U: meas[json.dumps(e[0], sort_keys=True)] = (e[0], float(e[1]), comp(e[0]))
ys0 = np.array([v[1] for v in meas.values()]); SEED = dict(meas)
class Ev:
    def map(self, batch):
        r = np.random.default_rng(len(batch)); st = {k: v[1] for k, v in SEED.items()}
        return [st.get(json.dumps(x, sort_keys=True), float(np.exp(np.log(np.median(ys0)) + 0.05 * r.standard_normal()))) for x in batch]
t0 = time.time(); E.product_bo3(a, Ev(), None, meas, proto, config, gs, comp); print(f'[dry] total {time.time() - t0:.0f}s', flush=True)
