"""E-0038 gs15 lock: the rerank_v2 lock rule (code/rerank_v2.py phase_lock) applied to objective records measured on gs15 / tf5
ONLY (never mixed with the 12-04 L40S records in results/objective/). Per arm: candidates = incumbent + the arm's 8 rank_v2
picks; pick = lowest JSD (ties: arch hash); HOLD if any candidate lacks a record or an arm has < 8 picks.
usage: python3 lock_tf5.py --obj <objective jsonl> --out <dir> [--rank results/rank_v2]   (stdlib only, no verdict file is read)"""
import argparse, json, os, time
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0038'
ap = argparse.ArgumentParser()
ap.add_argument('--obj', required=True); ap.add_argument('--out', required=True); ap.add_argument('--rank', default=f'{E}/results/rank_v2')
a = ap.parse_args()
K_PICK = 8
rk = json.load(open(f'{a.rank}/rank.json')); eps = {e['arch_hash']: e for e in json.load(open(f'{a.rank}/endpoints.json'))}
obj = {}
for x in open(a.obj):
    r = json.loads(x)
    # fix round 4: only the registered complete-window objective on all 16 windows (16,383 positions each) may lock
    assert r.get('objective') == 'complete_window' and r.get('n_windows') == 16 and r.get('n_positions_per_window') == [16383] * 16, (r['name'], r.get('objective'), r.get('n_windows'))
    if r.get('repeat', 0) == 0: obj.setdefault(r['arch_hash'], r)
inc = next(h for h, e in eps.items() if e['name'] == 'incumbent')
lock = {}
for arm in ('dependency', 'matched'):
    cands = [inc] + [p['arch_hash'] for p in rk['picks'] if p['arm'] == arm]
    miss = [eps[h]['name'] for h in cands if h not in obj]
    if miss or len(cands) < K_PICK + 1:
        lock[arm] = dict(hold=True, missing=miss, n_cands=len(cands)); continue
    best = min(cands, key=lambda h: (obj[h]['jsd'], h))
    lock[arm] = dict(arch_hash=best, name=eps[best]['name'], jsd=obj[best]['jsd'],
                     candidates=[(eps[h]['name'], obj[h]['jsd']) for h in cands])
lock['hold'] = any(lock[x].get('hold') for x in ('dependency', 'matched'))
if not lock['hold']:
    lock['identical_picks'] = lock['dependency']['arch_hash'] == lock['matched']['arch_hash']
lock['rank'] = f'{a.rank} (canonical endpoint before permutation, full old/new option signature in stratum, seed {rk["seed"]})'
lock['objective_records'] = os.path.abspath(a.obj); lock['platform'] = 'gs15 RTX PRO 6000, tf5 stack, sdpa (L40S records not used)'
lock['supersedes'] = 'results/lock/lock.json (12-04, L40S) and the planned results/lock_v2 (never written)'
lock['t_locked'] = time.strftime('%Y-%m-%dT%H:%M:%S'); lock['verdict_labels_read_before_lock'] = False
os.makedirs(a.out, exist_ok=True)
json.dump(lock, open(f'{a.out}/lock.json', 'w'), indent=1)
if not lock['hold']:
    cf = [dict(name=f'{arm}_pick', arch=eps[lock[arm]['arch_hash']]['arch']) for arm in ('dependency', 'matched')]
    if lock['identical_picks']: cf = cf[:1]
    json.dump(cf, open(f'{a.out}/cfgs.json', 'w'), indent=1)
print('LOCK_TF5', json.dumps({k: (v.get('name'), v.get('jsd')) if isinstance(v, dict) else v for k, v in lock.items()}))
