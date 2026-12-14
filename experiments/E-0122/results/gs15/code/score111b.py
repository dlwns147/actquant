"""E-0111 exec_2: score111 extended to the exec_2 pools (tf5 env, cd $TF5). Same scorers: MATH finalize87.score(row, 16384, tok) for sets
short200 / e90 / pm; ZebraLogic tasks99.zebra_score on the text after </think> for zebra (E-0106 gold) / pz (pool111_zebra gold); RULER common106.score.
  python score111b.py <rows dir>[,<rows dir>] --out per_unit.jsonl [--pools <X111>/items]
-> per_unit rows: arm, contest, set, id, k, value (MATH correct / Zebra cell_acc / RULER score), exact (Zebra puzzle), hit_cap, n_in, n_gen, switched,
preempted, pm (PM-KVQ thresholds used), src (rows dir)."""
import collections, glob, json, os, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0106/code']
dirs = sys.argv[1].split(','); out = sys.argv[sys.argv.index('--out') + 1]
pools = sys.argv[sys.argv.index('--pools') + 1] if '--pools' in sys.argv else '/SSD/actquant_rloop/E-0111/items'
ZG = {x['id']: x['gold'] for x in json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/zebra.json'))}
if os.path.exists(f'{pools}/pool111_zebra.json'): ZG.update({x['id']: x['gold'] for x in json.load(open(f'{pools}/pool111_zebra.json'))})
tok = None; U = []; RI = {}
for d in dirs:
    for fn in sorted(glob.glob(f'{d}/*.jsonl') + glob.glob(f'{d}/ru_*/*.jsonl')):
        b = os.path.basename(fn)
        if b.startswith('timing') or b.startswith('per_unit') or b.startswith('A0_'): continue
        for l in open(fn):
            r = json.loads(l); s = r['set']
            base = dict(arm=r['arm'], contest=r['contest'], set=s, id=r['id'], k=r.get('k', 0), bin=r.get('bin'), hit_cap=r['hit_cap'], n_in=r['n_in'],
                        n_gen=r['n_gen'], switched=r.get('switched'), preempted=r.get('preempted', 0), lstar=r.get('lstar'), pm=r.get('pm', False), src=d)
            if s in ('short200', 'e90', 'pm'):
                import finalize87 as F
                if tok is None:
                    from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
                r.setdefault('model', 'hybrid'); sc = F.score(r, 16384, tok); base.update(value=float(sc['correct']), exact=float(sc['correct']))
            elif s in ('zebra', 'pz'):
                from tasks99 import zebra_score
                g = ZG[r['id']]; g = json.loads(g.replace("'", '"')) if isinstance(g, str) else g
                z = zebra_score(r['text'].split('</think>')[-1], g); base.update(value=z['cell_acc'], exact=z['value'])
            else:
                import common106 as C
                if s not in RI: RI[s] = {x['id']: x for x in json.load(open(C.item_file(s)))}
                sc = C.score(s, RI[s][r['id']], r['text']); v = sc['value'] if isinstance(sc, dict) else sc; base.update(value=float(v), exact=float(v))
            U.append(base)
with open(out, 'w') as f:
    for u in U: f.write(json.dumps(u) + '\n')
T = collections.defaultdict(list)
for u in U: T[(u['arm'], u['set'])].append(u)
print('| arm | set | n | mean value | hit cap | switched |\n|---|---|---|---|---|---|')
for k in sorted(T):
    v = T[k]; print(f'| {k[0]} | {k[1]} | {len(v)} | {sum(x["value"] for x in v) / len(v):.3f} | {sum(x["hit_cap"] for x in v)} | {sum(bool(x["switched"]) for x in v)} |')
print(f'[score111b] {len(U)} rows -> {out}')
