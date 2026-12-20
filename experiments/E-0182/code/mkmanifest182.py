"""E-0182 step 0: provenance-checked manifest of NON-benchmark inputs for the cost computation (step 1) and the cost tables used in step 2. Run in aqrl_main."""
import json, hashlib, os, torch
R = '/SSD/actquant_rloop'
def sha(f, blk=1 << 24):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        while True:
            b = fh.read(blk)
            if not b: break
            h.update(b)
    return h.hexdigest()
cal76 = json.load(open(f'{R}/E-0132/items/cal76.json')); byidx = {x['idx']: x for x in cal76}
C = torch.load(f'{R}/E-0169/p1/cap_c24.pt', map_location='cpu'); items = C['items']
cap_rows = []
for r, i in enumerate(items):
    x = byidx[i]; lay = C['layers'][r][0]
    cap_rows.append(dict(row=r, idx=i, id=x['id'], dataset=x['bench'], source=x['source'], user_sha256=hashlib.sha256(x['user'].encode()).hexdigest(), decode_steps=int(lay['q'].shape[0])))
split = json.load(open(f'{R}/E-0178/split178.json'))
man = dict(
    purpose='E-0182 step 1 cost inputs: NON-benchmark only (DeepScaleR-Preview derived calib76, deduped vs MATH train+test, MATH-500, AIME24/25)',
    step1_capture=dict(file=f'{R}/E-0169/p1/cap_c24.pt', sha256=sha(f'{R}/E-0169/p1/cap_c24.pt'), items_file=f'{R}/E-0132/items/cal76.json', items_file_sha256=sha(f'{R}/E-0132/items/cal76.json'), rows=cap_rows,
                       capture_script=f'{R}/E-0169/p1/cap169.py (plain vLLM, W4 awqclipstd, fp32 state, 24 GDN layers; first 4 cal76 items)'),
    existing_cost_tables=dict(
        split178=dict(file=f'{R}/E-0178/split178.json', sha256=sha(f'{R}/E-0178/split178.json'), source=split['source'], traces=[dict(k=t['k'], id=t['id'], T=t['T'], ids_sha256=t['ids_sha256'], role=t['role']) for t in split['traces']],
                      note='captures t{k}_L{j}.pt were deleted; their derived tables are used as published: E-0179 cost2.npz / cost3.npz (traces 0-11 of this split; E-0178 rep outputs)'),
        c24_traces=dict(file=f'{R}/E-0155/data/c24_traces.json', sha256=sha(f'{R}/E-0155/data/c24_traces.json')),
        cost2=dict(file=f'{R}/E-0179/agg2/cost2.npz', sha256=sha(f'{R}/E-0179/agg2/cost2.npz')), cost3=dict(file=f'{R}/E-0179/agg3/cost3.npz', sha256=sha(f'{R}/E-0179/agg3/cost3.npz')),
        raw_agg2=[dict(file=f'{R}/E-0179/agg2/raw_t{k}.npz', sha256=sha(f'{R}/E-0179/agg2/raw_t{k}.npz')) for k in range(12)],
        eq8_published=dict(file=f'{R}/E-0128/p52/calib152.npz', sha256=sha(f'{R}/E-0128/p52/calib152.npz'), note='published Eq. 8 table: WikiText-2 calibration text (no benchmark item)')),
    excluded=[dict(file=f'{R}/E-0159/cap/cap_a.pt', reason='ZebraLogic capture (benchmark): used by E-0180 p1all180.sh replay; NOT used here'),
              dict(file='E-0180/poc/math200.json, zebra150.json; E-0172 MATH/zebra items', reason='benchmark items: not used in cost or truth')])
json.dump(man, open(f'{R}/E-0182/results/manifest.json', 'w'), indent=1); print(json.dumps(man['step1_capture'], indent=1)[:1500])
