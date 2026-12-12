"""E-0108: score run108 RULER rows with the official scorer (E-0106 common106.score = E-0099 tasks99 RULER), tf5 env (cd $TF5).
  python score108.py <rows dir> [--gold]
-> <rows dir>/scores.jsonl (cell, arm, id, doc, score, n_in, n_gen, hit_cap, preempted) and a cell x arm table on stdout.
--gold: also the scorer's gold / empty check on every item that has a row (gold text must score 1, '' must score 0)."""
import collections, glob, json, os, sys
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0106/code')
import common106 as C

ARMS = ['A0', 'R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']


def score_dir(d, gold=False):
    out, items, gl = [], {}, {}
    for fn in sorted(glob.glob(f'{d}/ru_*/*.jsonl') + glob.glob(f'{d}/he_*/*.jsonl')):
        if os.path.basename(fn).startswith('timing'): continue
        cell = os.path.basename(os.path.dirname(fn))
        if cell not in items: fi = C.item_file(cell); fi = fi if os.path.exists(fi) else f'/SSD/actquant_rloop/E-0108/items_extra/{cell}.json'; items[cell] = {x['id']: x for x in json.load(open(fi))}
        for l in open(fn):
            r = json.loads(l); x = items[cell][r['id']]
            sc = C.score(cell, x, r['text']); s = sc['value'] if isinstance(sc, dict) and 'value' in sc else sc
            out.append(dict(cell=cell, arm=r['arm'], id=r['id'], doc=r['doc'], score=s, n_in=r['n_in'], n_in_e106=r.get('n_in_e106'), n_gen=r['n_gen'],
                            hit_cap=r['hit_cap'], preempted=r['preempted']))
            if gold and (cell, r['id']) not in gl:
                gt = C.gold_text(cell, x); gl[(cell, r['id'])] = (C.score(cell, x, gt)['value'], C.score(cell, x, '')['value'])
    with open(f'{d}/scores.jsonl', 'w') as f:
        for o in out: f.write(json.dumps(o) + '\n')
    return out, gl


if __name__ == '__main__':
    d = sys.argv[1]; out, gl = score_dir(d, '--gold' in sys.argv)
    T = collections.defaultdict(list)
    for o in out: T[(o['cell'], o['arm'])].append(o)
    cells = sorted({o['cell'] for o in out}, key=lambda c: (int(c.split('@')[1][:-1]), c)); arms = [a for a in ARMS if any(o['arm'] == a for o in out)]
    print('| cell | ' + ' | '.join(arms) + ' |'); print('|---|' + '---|' * len(arms))
    for c in cells:
        print(f'| {c} | ' + ' | '.join((lambda v: f"{sum(x['score'] for x in v) / len(v):.2f} (n {len(v)})" if v else '-')(T[(c, a)]) for a in arms) + ' |')
    tok_mis = sum(1 for o in out if o['n_in_e106'] is not None and o['n_in'] != o['n_in_e106'])
    print(f"rows {len(out)}; hit cap {sum(o['hit_cap'] for o in out)}; preempted rows {sum(1 for o in out if o['preempted'])}; n_in != E-0106 n_in: {tok_mis}")
    if gl:
        g = [v[0] for v in gl.values()]; e = [v[1] for v in gl.values()]
        print(f'gold check: {len(gl)} items, gold score mean {sum(g) / len(g):.3f} (min {min(g)}), empty score mean {sum(e) / len(e):.3f} (max {max(e)})')
