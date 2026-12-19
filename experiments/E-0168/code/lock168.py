"""E-0168 p3: freeze plans, byte ledgers, forecasts and hash everything under results/lock/. Run from the project root after a1_168.py and the B1 search (pulled to results/data/b1).
Forecast orders (lower score = predicted better): eq8 = sum of the 2K Eq. 8 table (calib152, all 7 width columns, so G7's width-16 pivots are priced); a1 = 1000 x (heads at a width that fails the A1 feasibility bound) + eq8
(width 16 counted feasible: not measured); b1 = mean JS to the original-weights bf16 teacher on the 8 WikiText prefixes (whole-plan replay)."""
import sys, json, glob, hashlib, os, numpy as np
sys.path.insert(0, 'experiments/E-0167/code'); import p1
L = 'experiments/E-0168/results/lock/'; PL = ['G7', 'DB7', 'A1', 'A1sham', 'B1']; menu = p1.menu
b = {'G7': np.load(L + 'bits_G7_E0159.npy').astype(int), 'DB7': np.load(L + 'plans/DB7.npy').astype(int), 'A1': np.load(L + 'plans/A1.npy').astype(int), 'A1sham': np.load(L + 'plans/A1sham.npy').astype(int)}
b['B1'] = np.load('experiments/E-0168/results/data/b1/B1.npy').astype(int); assert (b['DB7'] == np.load('experiments/E-0128/results/p52/bits_DB7.npy')).all()
for k, v in b.items(): np.save(L + f'plans/{k}.npy', v.astype(np.int8))
Z = np.load('experiments/E-0128/results/p52/calib152.npz'); c7 = Z['cost'].astype(float); cols = {int(w): i for i, w in enumerate(Z['widths'])}
eq8 = {k: float(sum(c7[h, cols[int(v[h])]] for h in range(768))) for k, v in b.items()}
dt = np.load(L + 'drift_table.npz'); allowed = dt['allowed']
nd = {k: int(sum(1 for h in range(768) if int(v[h]) in menu and not allowed[h, menu.index(int(v[h]))])) for k, v in b.items()}
jsd = json.load(open('experiments/E-0168/results/data/b1/five_jsd.json'))
fc = dict(orders=dict(eq8=eq8, a1={k: 1000 * nd[k] + eq8[k] for k in PL}, b1={k: jsd['bf16'][k] for k in PL}),
          diagnostic_matched_reference_jsd=jsd['matched'], a1_heads_at_disallowed_width=nd,
          coverage=dict(eq8='10/10 pairs (all widths priced by the table)', a1='6/10 pairs fully measured; the 4 pairs with G7 involve 32 heads at width 16 (out of the drift menu, counted feasible)', b1='10/10 pairs (replay covers width 16)',
                        out_of_menu_plans=['G7 (width-16 pivots on 32 heads)']))
json.dump(fc, open(L + 'forecast.json', 'w'), indent=1, sort_keys=True)
led = {}
for k, v in b.items():
    hist = {int(w): int((v == w).sum()) for w in sorted(set(v.tolist()))}
    led[k] = dict(hist=hist, bytes=(p1.by(v) if set(hist) <= set(menu) else 6998368), bytes_source='E-0167 mkp138 ledger' if set(hist) <= set(menu) else 'E-0159 plans159.json (G7 ledger, 16-bit pivots)', heads_changed_vs_DB7=int((v != b['DB7']).sum()), sha256=hashlib.sha256(v.astype(np.int8).tobytes()).hexdigest())
led['cap'] = 6998368; json.dump(led, open(L + 'ledgers.json', 'w'), indent=1)
assert all(led[k]['bytes'] == 6998368 for k in PL), {k: led[k]['bytes'] for k in PL}
H = {}
for f in sorted(glob.glob(L + '**/*', recursive=True)) + sorted(glob.glob('experiments/E-0168/code/*')):
    if os.path.isfile(f) and not f.endswith('LOCK.sha256.json') and '__pycache__' not in f and 'exec_' not in f: H[f] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
json.dump(H, open(L + 'LOCK.sha256.json', 'w'), indent=1, sort_keys=True); print(len(H), 'files hashed'); print(json.dumps(fc['orders'], indent=0)[:900]); print(led)
