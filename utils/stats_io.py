"""One archive file per search instead of one per round (user 11-11: 'why does awq table have so many files?').
Every search rewrites its WHOLE archive each round, so iter_<k>.stats (k < newest) only repeated the first entries of the newest
file (checked on all 222 finished searches by script/prune_search_iters.py: every older archive is a prefix of the newest).
write_round() writes iter_<r>.stats atomically, records the round's small fields (everything but archive / candidates, plus the
archive and candidate counts) in iter_history.json, and deletes the older iter_<k>.stats with 0 < k < r. iter_0.stats (the seed /
DOE file other runs point at) is never deleted. read_round() rebuilds an older round from the newest file and the history (the
archive is append-only, so round k's archive = the first n_archive entries)."""
import os
import re
import json

_RX = re.compile(r'^iter_(\d+)\.stats$')


def _rounds(out_dir):
    return sorted(int(m.group(1)) for m in map(_RX.match, os.listdir(out_dir)) if m)


def write_round(out_dir, r, stats):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f'iter_{r}.stats'); tmp = f'{p}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(stats, f)
    os.replace(tmp, p)
    if not r:
        return p
    hp = os.path.join(out_dir, 'iter_history.json')
    hist = json.load(open(hp)) if os.path.exists(hp) else {}
    h = {k: v for k, v in stats.items() if k not in ('archive', 'candidates')}
    h['n_archive'] = len(stats.get('archive') or []); h['n_candidates'] = len(stats.get('candidates') or [])
    hist[str(r)] = h
    with open(f'{hp}.tmp', 'w') as f:
        json.dump(hist, f, default=str)
    os.replace(f'{hp}.tmp', hp)
    for k in _rounds(out_dir):
        if 0 < k < r:
            try: os.remove(os.path.join(out_dir, f'iter_{k}.stats'))
            except OSError: pass
    return p


def read_round(out_dir, r):
    """The stats of round r: its own file if it is still there, else rebuilt from the newest file + iter_history.json."""
    p = os.path.join(out_dir, f'iter_{r}.stats')
    if os.path.exists(p):
        return json.load(open(p))
    hist = json.load(open(os.path.join(out_dir, 'iter_history.json')))[str(r)]
    last = json.load(open(os.path.join(out_dir, f'iter_{_rounds(out_dir)[-1]}.stats')))
    st = {k: v for k, v in hist.items() if k not in ('n_archive', 'n_candidates')}
    st['archive'] = last['archive'][:hist['n_archive']]; st['candidates'] = []
    return st
