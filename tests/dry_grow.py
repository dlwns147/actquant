"""GPU dry run of --grow_parts (2026-11-01, PROJECT.md item (62)): the Llama / Qwen stage-2 settings of the moo4_gbg16abs run,
3 rounds, fake evaluator (seed values for seed configs, noise around the seed median otherwise). Checks: the sets grow by --batch
per part per round, every grown member keeps its parent's cost, grown configs get picked and measured, time per round.
    python tests/dry_grow.py <model>"""
import sys, json, os, argparse, time, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests')
import elite_search as E
from tests.dbs_search import load
from utils.func import get_net_info
m = sys.argv[1] if len(sys.argv) > 1 else 'Llama-3.1-8B-Instruct'
a = argparse.Namespace(**json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_gbg16abs/iter_200.stats'))['elite_search'])
a.rounds = 3; a.resume = False; a.grow_parts = True
a.out = f'save/awq_table/bo3/dry_grow_{m[:5]}'; os.makedirs(a.out, exist_ok=True)
config = json.load(open(a.config))[m]; gs = {'w': 128, 'k': 128, 'v': 128}
comp = lambda ar: (lambda ni: (ni['wbits'], ni['eff_kvbits']))(get_net_info(ar, config, gs))
meas = {}; proto = None
for sp in a.seed_stats:
    s, U = load(sp); proto = proto or s['protocol']
    for e in U: meas[json.dumps(e[0], sort_keys=True)] = (e[0], float(e[1]), comp(e[0]))
ys0 = np.array([v[1] for v in meas.values()]); SEED = dict(meas); NB = []
class Ev:
    def map(self, batch):
        r = np.random.default_rng(len(NB)); NB.append(batch); st = {k: v[1] for k, v in SEED.items()}
        return [st.get(json.dumps(x, sort_keys=True), float(np.exp(np.log(np.median(ys0)) + 0.05 * r.standard_normal()))) for x in batch]
t0 = time.time(); E.product_bo3(a, Ev(), None, meas, proto, config, gs, comp)
# grown members picked? (a measured config whose attention or MLP part is in no stage-1 set)
A_ = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']; M_ = ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
SA = {json.dumps({n: e[0]['q']['w'][n] for n in A_}, sort_keys=True) for e in load(a.attn_stats)[1]}
SM = {json.dumps({n: e[0]['q']['w'][n] for n in M_}, sort_keys=True) for e in load(a.mlp_stats)[1]}
for i, b in enumerate(NB):
    na = sum(json.dumps({n: x['q']['w'][n] for n in A_}, sort_keys=True) not in SA for x in b)
    nm = sum(json.dumps({n: x['q']['w'][n] for n in M_}, sort_keys=True) not in SM for x in b)
    print(f'[dry] batch {i + 1}: {len(b)} configs, {na} with a grown attention part, {nm} with a grown MLP part', flush=True)
print(f'[dry] total {time.time() - t0:.0f}s', flush=True)
