"""E-0108 exec_3: score run108z rows (tf5 env, cd $TF5). python score108z.py <rows dir> [--gold]
E-0099 tasks99.zebra_score on the text after </think> -> <dir>/zebra_scores.jsonl (arm, id, size, value, cell_acc, parsed, hit_cap, n_in, n_gen, preempted).
--gold: scorer check on the gold table (must give 1.0) and on '' (must give 0.0)."""
import collections, glob, json, os, sys
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code')
from tasks99 import zebra_score
ITEMS = '/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/zebra.json'
ARMS = ['A0', 'R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']
d = sys.argv[1]; items = {x['id']: x for x in json.load(open(ITEMS))}; out = []
for fn in sorted(glob.glob(f'{d}/zebra/*.jsonl')):
    if os.path.basename(fn).startswith('timing'): continue
    for l in open(fn):
        r = json.loads(l); s = zebra_score(r['text'].split('</think>')[-1], items[r['id']]['gold'])
        out.append(dict(arm=r['arm'], id=r['id'], size=r['size'], value=s['value'], cell_acc=s['cell_acc'], parsed=s['parsed'], hit_cap=r['hit_cap'], n_in=r['n_in'], n_gen=r['n_gen'], preempted=r['preempted']))
with open(f'{d}/zebra_scores.jsonl', 'w') as f:
    for o in out: f.write(json.dumps(o) + '\n')
T = collections.defaultdict(list)
for o in out: T[o['arm']].append(o)
print('| arm | n | cell_acc | value | parsed | hit_cap | mean n_gen |\n|---|---|---|---|---|---|---|')
for a in ARMS:
    v = T.get(a)
    if v: print(f"| {a} | {len(v)} | {sum(o['cell_acc'] for o in v) / len(v):.3f} | {sum(o['value'] for o in v) / len(v):.3f} | {sum(o['parsed'] for o in v) / len(v):.2f} | {sum(o['hit_cap'] for o in v) / len(v):.2f} | {sum(o['n_gen'] for o in v) / len(v):.0f} |")
if '--gold' in sys.argv:
    g = []
    for x in items.values():
        gold = x['gold']; js = {f'House {i + 1}': {gold['header'][j]: r[j] for j in range(1, len(gold['header']))} for i, r in enumerate(gold['rows'])}
        g.append((zebra_score('```json\n' + json.dumps({'reasoning': '', 'solution': js}) + '\n```', gold), zebra_score('', gold)))
    print(f"gold check: {len(g)} items, gold value mean {sum(a['value'] for a, _ in g) / len(g):.3f} cell_acc {sum(a['cell_acc'] for a, _ in g) / len(g):.3f}; empty value max {max(b['value'] for _, b in g)} cell_acc max {max(b['cell_acc'] for _, b in g)}")
