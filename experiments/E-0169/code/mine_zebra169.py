"""E-0169 p3: mine the public ZebraLogic (grid_mode test, 1000) clue grammar -> templates.json (categories, pools, intro lines, NP templates per header/position/value,
clue-type mix and clue-count stats per grid). CPU only, local. usage: python mine_zebra169.py zebra.parquet out.json"""
import pyarrow.parquet as pq, re, collections, json, sys, statistics
T = pq.read_table(sys.argv[1]).to_pylist()
REL = [('between1', r'^There is one house between (.+) and (.+)\.$'), ('between2', r'^There are two houses between (.+) and (.+)\.$'),
       ('next', r'^(.+) and (.+) are next to each other\.$'), ('left_direct', r'^(.+) is directly left of (.+)\.$'), ('left_some', r'^(.+) is somewhere to the left of (.+)\.$'),
       ('right_some', r'^(.+) is somewhere to the right of (.+)\.$'), ('not_in', r'^(.+) is not in the (\w+) house\.$'), ('in', r'^(.+) is in the (\w+) house\.$'), ('same', r'^(.+) is (.+)\.$')]
MID = {'between1', 'between2'}
intro_t = collections.defaultdict(collections.Counter); pool = collections.defaultdict(set); order_pos = collections.defaultdict(list)
tm = collections.defaultdict(lambda: collections.defaultdict(collections.Counter)); nclue = collections.defaultdict(list); ctype = collections.defaultdict(collections.Counter)
nn = collections.Counter(); skipped = 0; pend = []; ncat = collections.Counter(); plen = collections.defaultdict(list)
def intro(p):
    out = []
    for l in p.split('## Clues:')[0].split('\n'):
        if l.startswith(' - '):
            m = re.match(r' - (.+?): (.+)$', l); out.append((m.group(1), re.findall(r'`([^`]+)`', m.group(2))))
    return out
def find(np, vals):
    """longest value occurrence; returns (headers-with-that-value list, value, len, match)"""
    best = None
    for h, v in vals:
        for m in re.finditer(r'(?<![\w])' + re.escape(v) + r'(?![\w])', np, flags=re.I):
            if best is None or len(v) > best[2]: best = (h, v, len(v), m)
    if best is None: return None
    hs = [h for h, v in vals if v.lower() == best[1].lower()]
    return (hs,) + best[1:]
for r in T:
    it = intro(r['puzzle']); hs = r['solution']['header'][1:]; vals = []
    for (t, vs), h in zip(it, hs):
        intro_t[h][t] += 1; pool[h] |= set(vs); vals += [(h, v) for v in vs]
    for pos, h in enumerate(hs): order_pos[h].append(pos)
    ncat[r['size']] = len(hs); plen[r['size']].append(len(r['puzzle']))
    cl = [re.sub(r'^\d+\. ', '', c) for c in r['puzzle'].split('## Clues:')[1].strip().split('\n')]; nclue[r['size']].append(len(cl))
    for s in cl:
        for name, rx in REL:
            m = re.match(rx, s)
            if m: break
        ctype[r['size']][name] += 1
        if name in ('in', 'not_in'): nps = [m.group(1)]
        elif name == 'same':
            # all splits at ' is '; take the split where both sides hold a value
            body = s[:-1]; cands = []
            for sp in re.finditer(r' is ', body):
                a, b = body[:sp.start()], body[sp.end():]
                if find(a, vals) and find(b, vals): cands.append((a, b))
            if not cands: skipped += 1; continue
            nps = list(cands[0])
        else: nps = [m.group(1), m.group(2)]
        for i, np_ in enumerate(nps):
            f = find(np_, vals)
            if not f: skipped += 1; continue
            hs_, v, _, mm = f; sub = np_[mm.start():mm.end()]
            if sub == v: ph = '{v}'
            elif sub == v.capitalize() or sub == v.title(): ph = '{V}'
            else: skipped += 1; continue
            t = np_[:mm.start()] + ph + np_[mm.end():]
            posc = 'mid' if (name in MID or i == 1) else 'init'
            if posc == 'init' and t.startswith('The '): t = 't' + t[1:]
            pend.append((hs_, posc, t, v))
for hs_, posc, t, v in pend:
    if len(hs_) == 1: tm[hs_[0]][posc][t] += 1; tm[hs_[0]][posc + '|' + v][t] += 1
amb = [x for x in pend if len(x[0]) > 1]
for hs_, posc, t, v in amb:
    ok = [h for h in hs_ if len(hs_) > 1 and t in tm[h][posc]]
    if len(ok) != 1: ok = [h for h in hs_ if h == 'Name'] if t == '{v}' else []
    if len(ok) == 1: tm[ok[0]][posc][t] += 1; tm[ok[0]][posc + '|' + v][t] += 1
# type mix and counts
out = dict(pool={h: sorted(v) for h, v in pool.items()}, intro={h: intro_t[h].most_common(1)[0][0] for h in intro_t},
           tmpl={h: {k: dict(c) for k, c in d.items()} for h, d in tm.items()},
           stats={sz: dict(n=len(nclue[sz]), mean=statistics.mean(nclue[sz]), lo=min(nclue[sz]), hi=max(nclue[sz]), types=dict(ctype[sz]), mean_len=statistics.mean(plen[sz]), ncat=ncat[sz]) for sz in nclue},
           skipped=skipped)
json.dump(out, open(sys.argv[2], 'w'), indent=0, sort_keys=True)
print('skipped NPs', skipped, 'headers', len(out['pool']), len(tm))
