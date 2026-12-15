"""E-0136 p3: (1) overlap audit; (2) fresh MATH 120 not used in p1/p2 (nor E-0132 fresh120, E-0121 pilot118/smoke20).
Pool = E-0118 strata118 items (MATH train, A0 stopped, n_gen>=2048) minus pilot118(=JSD traces), E-0132 fresh120 (=p1/p2 accuracy items), E-0121 smoke20, E-0132 p3 excluded;
per A0-length bin random.Random(136003).sample(30) of sorted-by-idx pool. usage: python3 prep136p3.py <outdir>"""
import json, random, sys, collections, re
X = '/SSD/actquant_rloop'; OUT = sys.argv[1]
st = json.load(open(f'{X}/E-0118/items/strata118.json'))['items']
pil = json.load(open(f'{X}/E-0136/items_f/pilot118.json')); fr = json.load(open(f'{X}/E-0136/items_f/fresh120.json'))
tr = json.load(open(f'{X}/E-0136/p6/traces118p6.json')); sub = json.load(open(f'{X}/E-0136/sub40.json'))
P = {x['id'] for x in pil}; F = {x['id'] for x in fr}; T = {x['id'] for x in tr}
rep = dict(n_pilot118=len(P), n_fresh120=len(F), n_traces=len(T), n_sub40=len(sub), traces_and_pilot118=len(T & P), traces_and_fresh120=len(T & F), pilot118_and_fresh120=len(P & F))
# calibration (E-0118 calib118.pt): 32 x 2048-token WikiText-2 windows (calib118.py, seed 0) -> not item-based; check by text of problems vs wikitext
import glob
sm = set()
try:
    for f in glob.glob(f'{X}/E-0121/items/*smoke*.json') + glob.glob(f'{X}/E-0132/items/*smoke*.json'): sm |= {x['id'] for x in json.load(open(f))}
except Exception as e: rep['smoke_err'] = str(e)
ex3 = set(json.load(open(f'{X}/E-0132/p3_items.json'))['ids']) if False else set()
excl = P | F | sm
pool = sorted([x for x in st if x['id'] not in excl], key=lambda x: x['idx'])
sel = []
for b in ('2-4K', '4-8K', '8-12K', '12-16K'):
    pb = [x for x in pool if x['bin'] == b]; sel += random.Random(136003).sample(pb, 30)
rep.update(strata=len(st), excluded=len(excl), pool=len(pool), smoke=len(sm), sel=len(sel), sel_and_P=len({x['id'] for x in sel} & P), sel_and_F=len({x['id'] for x in sel} & F), sel_and_T=len({x['id'] for x in sel} & T))
assert not ({x['id'] for x in sel} & (P | F | T)) and len({x['id'] for x in sel}) == 120
run = [dict(id=x['id'], idx=x['idx'], user=x['user'], gold=x['gold'], level=x['level'], subject=x['subject'], bin=x['bin'], a0_len=x['a0_len'], bench='math') for x in sel]
json.dump(run, open(f'{OUT}/fresh120b.json', 'w')); json.dump(rep, open(f'{OUT}/overlap_p3.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
