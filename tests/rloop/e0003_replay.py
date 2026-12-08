"""E-0003 (rloop, 2026-12-03): archive-lookup replay of the Qwen3 stage-2 search (tests/elite_search.py product_bo3,
acq=hvi / segp / moo / exact) with the archived arguments. The evaluator never runs the model: it returns the archived J of
an exact allocation match (cache hit) and NaN on a miss (recorded). Purpose: (1) replay seed 0 and compare the proposed
round-r batches with the archived rows 520+50(r-1) .. 520+50r; (2) for new seeds, measure the exact-hit fraction of the
round-1 batch (the only round whose proposals do not depend on unmeasured values).
usage: python3 -u tests/rloop/e0003_replay.py --seed S --rounds R --out <json>"""
import sys, os, json, argparse, time, tempfile
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests')
import elite_search as E
from tests.dbs_search import load
from utils.func import get_net_info

p = argparse.ArgumentParser(); p.add_argument('--seed', type=int, required=True); p.add_argument('--rounds', type=int, default=1)
p.add_argument('--out', required=True); p.add_argument('--archive', default='save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats')
cli = p.parse_args()
A = json.load(open(cli.archive)); arc = A['archive']
key = lambda x: json.dumps(x, sort_keys=True)
J = {key(r[0]): float(r[1]) for r in arc}; pos = {key(r[0]): i for i, r in enumerate(arc)}
a = argparse.Namespace(**A['elite_search']); a.seed = cli.seed; a.rounds = cli.rounds; a.resume = False
for k_, v_ in dict(price_adj='', value='', loss_func='').items():
    if not hasattr(a, k_): setattr(a, k_, v_)
a.out = tempfile.mkdtemp(prefix=f'e0003_s{cli.seed}_', dir='/tmp')
config = json.load(open(a.config))[a.model_name]; gs = {'w': 128, 'k': 128, 'v': 128}
comp = lambda ar: (lambda ni: (ni['wbits'], ni['eff_kvbits']))(get_net_info(ar, config, gs))
meas = {}; proto = None
for sp in a.seed_stats:
    s, U = load(sp); proto = proto or s['protocol']
    for e in U: meas[key(e[0])] = (e[0], float(e[1]), comp(e[0]))
n_seed = len(meas)
calls = []
class Ev:
    def map(s, batch):
        out, rec = [], []
        for x in batch:
            if '_docs' in x: raise SystemExit('unexpected per-document call')
            k_ = key(x); h = k_ in J
            out.append(J[k_] if h else float('nan')); rec.append(dict(hit=h, archive_pos=pos.get(k_), J=J.get(k_)))
        calls.append(rec); return out
t0 = time.time()
E.product_bo3(a, Ev(), None, meas, proto, config, gs, comp)
# calls[0] is the 6-config pool check; later calls are the round batches
rounds = []
for r, rec in enumerate(calls[1:], 1):
    exp = list(range(n_seed + 50 * (r - 1), n_seed + 50 * r))
    got = [q['archive_pos'] for q in rec]
    rounds.append(dict(round=r, n=len(rec), hits=sum(q['hit'] for q in rec), positions=got,
                       match_archived_round_set=sorted([g for g in got if g is not None]) == exp,
                       match_archived_round_order=got == exp, rows=rec))
res = dict(seed=cli.seed, rounds_run=cli.rounds, n_seed_configs=n_seed, n_archive=len(arc), pool_check=calls[0],
           rounds=rounds, secs=time.time() - t0, gpu=(__import__('torch').cuda.get_device_name(0) if __import__('torch').cuda.is_available() else 'cpu'))
os.makedirs(os.path.dirname(cli.out), exist_ok=True); json.dump(res, open(cli.out, 'w'), indent=1)
for q in rounds: print(f"[e0003] seed {cli.seed} round {q['round']}: {q['hits']}/{q['n']} archive hits, same set as archived round: {q['match_archived_round_set']}, same order: {q['match_archived_round_order']}", flush=True)
print(f'[e0003] done in {time.time() - t0:.0f}s on {res["gpu"]}', flush=True)
