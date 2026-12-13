"""E-0111 exec_2 item pools (CPU, E-0097 env in aqrl_main).  python prep111.py <out_dir>
MATH: E-0097 prep97 pool rule verbatim (hendrycks_math test, Level 3-5, boxed gold, same row index = idx, same prompt = problem + SUF; minus MATH-500
texts, E-0078/85/87/89/90 idx + texts, E-0094 calibration texts) MINUS every MATH item used by E-0087..E-0110: E-0097 new200 + calib48, E-0100 short200,
and every 'math|<idx>' id that appears in any .json / .jsonl under E-0087..E-0110 (gs15 /SSD/actquant_rloop/E-0xxx and the work checkout, plus the
cluster checkout; data/used_scan_*.txt, grep of '"id": "math|..."'), by idx and by problem text.
Zebra: E-0099 tasks99 rule verbatim (WildEval/ZebraLogic grid_mode test parquet, sizes n, m in 4..6, ZeroEval ZEBRA_GRID template) minus every
'zebra|<id>' seen the same way (E-0106 / E-0108 / E-0111 exec_1's 100 items included). The ZEBRA_GRID template is recovered from the E-0106 items
(template = an E-0106 item's user text with its puzzle / json template put back as placeholders) and checked to rebuild all 100 E-0106 items exactly.
New Zebra items get idx = 30000 + j (j = parquet order) so production seeds 64000 + idx + k do not collide with MATH idx."""
import collections, glob, json, os, re, sys
import mathitems as I, mathscore as M
from datasets import load_dataset
import pyarrow.parquet as pq
OUT = sys.argv[1]; X = '/SSD/actquant_rloop/work/rloop/experiments/'; D111 = '/SSD/actquant_rloop/E-0111/data'
key = lambda t: ''.join(t.split()); rows = []
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
m5 = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}
i78 = json.load(open(X + 'E-0078/results/items.json'))['ids']; i85 = [x['idx'] for x in json.load(open(X + 'E-0085/results/items/math.json'))]
i87 = [x['idx'] for x in json.load(open(X + 'E-0087/results/items/items.json')) if x['bench'] == 'math']
i89 = [x['idx'] for x in json.load(open(X + 'E-0089/results/items/math.json'))]
i90 = [x['idx'] for x in json.load(open(X + 'E-0090/results/items/items.json'))]
cal = {key(x['problem']) for x in json.load(open(X + 'E-0094/results/calib_candidates.json'))['items']}
i97 = [x['idx'] for x in json.load(open(X + 'E-0097/results/items/new200.json'))]
c48 = json.load(open(X + 'E-0097/results/items/calib48.json'))
c48t = {key(x.get('problem') or x.get('user', '').replace(SUF, '')) for x in c48}; c48i = [x['idx'] for x in c48 if 'idx' in x]
s200 = json.load(open('/SSD/actquant_rloop/E-0100/short200.json')); i100 = [x['idx'] for x in s200]
scan = collections.defaultdict(set); scanf = collections.Counter()
for fn in sorted(glob.glob(f'{D111}/used_scan_*.txt')):
    for l in open(fn):
        m = re.search(r'^(.*?):"id": ?"((?:math|zebra)\|[^"]+)"$', l.strip())
        if m: scan[m.group(2).split('|')[0]].add(m.group(2).split('|', 1)[1]); scanf[m.group(1)] += 1
smath = {int(v) for v in scan['math'] if v.isdigit()}
prev97 = set(i78 + i85 + i87 + i89 + i90)
used_idx = prev97 | set(i97) | set(i100) | set(c48i) | smath
used_txt = m5 | {key(rows[i][1]) for i in used_idx if i < len(rows)} | cal | c48t
el97 = [r[0] for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in (m5 | {key(rows[i][1]) for i in prev97} | cal) and r[0] not in prev97]
el = [r[0] for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in used_txt and r[0] not in used_idx]
mk = lambda x: dict(id=f'math|{x[0]}', bench='math', idx=x[0], user=x[1] + SUF, gold=x[2], level=x[4], subject=x[3])
math = [mk(rows[i]) for i in el]
# ---- Zebra
e106 = json.load(open(X + 'E-0106/results/raw/items/zebra.json'))
tab = pq.read_table(f'{D111}/zebra_grid_test.parquet').to_pylist(); byid = {r['id']: r for r in tab}
def jt(r):
    n = int(r['size'].split('*')[0]); head = r['solution']['header']
    return json.dumps(dict(reasoning='___', solution={f'House {i + 1}': {c: '___' for c in head[1:]} for i in range(n)}), indent=4)
x0 = e106[0]; r0 = byid[x0['id'].split('|', 1)[1]]; u0 = x0['messages'][-1]['content']
assert u0.count(r0['puzzle']) == 1 and u0.count(jt(r0)) == 1
TPL = u0.replace(r0['puzzle'], '{puzzle}').replace(jt(r0), '{json_template}')
def zitem(r, idx):
    n, m = map(int, r['size'].split('*')); head = r['solution']['header']; rws = r['solution']['rows']
    return dict(id=f'zebra|{r["id"]}', doc=f'zebra|{r["id"]}', gold=dict(header=head, rows=rws), meta=dict(size=r['size']),
                messages=[dict(role='user', content=TPL.replace('{puzzle}', r['puzzle']).replace('{json_template}', jt(r)))], think=True, prefix='', idx=idx)
nrb = 0
for x in e106:
    y = zitem(byid[x['id'].split('|', 1)[1]], 0)
    nrb += (y['messages'] == x['messages'] and y['gold'] == x['gold'] and x['think'] in (True, 'True') and x['prefix'] == '')
assert nrb == len(e106), (nrb, len(e106))
zused = scan['zebra'] | {x['id'].split('|', 1)[1] for x in e106}
zel = [(j, r) for j, r in enumerate(tab) if all(int(v) in (4, 5, 6) for v in r['size'].split('*')) and r['id'] not in zused]
zebra = [zitem(r, 30000 + j) for j, r in zel]
os.makedirs(OUT, exist_ok=True)
json.dump(math, open(f'{OUT}/pool111_math.json', 'w')); json.dump(zebra, open(f'{OUT}/pool111_zebra.json', 'w'))
cnt = lambda L, f: dict(sorted(collections.Counter(f(x) for x in L).items()))
info = dict(math=dict(pool97_rule=len(el97), excluded_new=dict(new200=len(i97), short200=len(i100), calib48=len(c48), scan_math_ids=len(smath)),
                      eligible=len(math), levels=cnt(math, lambda x: x['level'])),
            zebra=dict(parquet_rows=len(tab), size_4to6=sum(all(int(v) in (4, 5, 6) for v in r['size'].split('*')) for r in tab), used_ids=len(zused),
                       eligible=len(zebra), sizes=cnt(zebra, lambda x: x['meta']['size']), e106_rebuilt=nrb),
            scan_files=len(scanf), scan_top=scanf.most_common(8))
json.dump(info, open(f'{OUT}/pool111_info.json', 'w'), indent=1); print(json.dumps(info, indent=1))
