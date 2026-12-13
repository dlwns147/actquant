"""E-0111: score run111 rows with the production scorers (tf5 env, cd $TF5): MATH finalize87.score(row, 16384, tok) (as E-0108 joint108 /
score98v), ZebraLogic tasks99.zebra_score on the text after </think> (score108z), RULER common106.score (score108).
  python score111.py <rows dir> [--out per_unit.jsonl]
-> per_unit rows (arm, contest, set, id, k, bin, value [MATH correct / Zebra cell_acc / RULER score], exact (Zebra puzzle), hit_cap, n_in, n_gen,
switched, preempted) + an arm x (set, bin) table on stdout."""
import collections, glob, json, os, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0106/code']
d = sys.argv[1]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else f'{d}/per_unit.jsonl'
rows = []
for fn in sorted(glob.glob(f'{d}/*.jsonl') + glob.glob(f'{d}/ru_*/*.jsonl')):
    b = os.path.basename(fn)
    if b.startswith('timing') or b == os.path.basename(out) or b.startswith('per_unit'): continue
    rows += [json.loads(l) for l in open(fn)]
tok = None; U = []; ZI = RI = None
for r in rows:
    s = r['set']; base = dict(arm=r['arm'], contest=r['contest'], set=s, id=r['id'], k=r.get('k', 0), bin=r['bin'], hit_cap=r['hit_cap'], n_in=r['n_in'],
                              n_gen=r['n_gen'], switched=r.get('switched'), preempted=r.get('preempted', 0), lstar=r.get('lstar'), a0_n=r.get('a0_n'))
    if s in ('short200', 'e90'):
        import finalize87 as F
        if tok is None:
            from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
        r.setdefault('model', 'hybrid')                   # run98v rows carry model='hybrid' (finalize87 picks the think / end tokens by it)
        sc = F.score(r, 16384, tok); base.update(value=float(sc['correct']), exact=float(sc['correct']))
    elif s == 'zebra':
        from tasks99 import zebra_score
        if ZI is None: ZI = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/zebra.json'))}
        z = zebra_score(r['text'].split('</think>')[-1], ZI[r['id']]['gold']); base.update(value=z['cell_acc'], exact=z['value'])
    else:
        import common106 as C
        if RI is None: RI = {}
        if s not in RI: RI[s] = {x['id']: x for x in json.load(open(C.item_file(s)))}
        sc = C.score(s, RI[s][r['id']], r['text']); v = sc['value'] if isinstance(sc, dict) else sc; base.update(value=float(v), exact=float(v))
    U.append(base)
with open(out, 'w') as f:
    for u in U: f.write(json.dumps(u) + '\n')
T = collections.defaultdict(list)
for u in U: T[(u['arm'], u['set'] if u['set'] in ('zebra',) or '@' in u['set'] else 'math', u['bin'])].append(u)
print('| arm | set | bin | n | mean value | hit cap | switched |\n|---|---|---|---|---|---|---|')
for k in sorted(T):
    v = T[k]; print(f'| {k[0]} | {k[1]} | {k[2]} | {len(v)} | {sum(x["value"] for x in v) / len(v):.3f} | {sum(x["hit_cap"] for x in v)} | {sum(bool(x["switched"]) for x in v)} |')
print(f'[score111] {len(U)} rows -> {out}')
