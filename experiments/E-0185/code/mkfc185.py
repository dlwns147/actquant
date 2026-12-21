"""mkfc185.py: oracle circularity test specs (consult 1221-2330, frozen 12-21) from the matched-energy fold replay specs fm{T,S}_{0..3}.
Same 8 T + 8 S histories, windows, seeds. Rows per history: EX (reference), FBZ, FBXA_W / FBXB_W (oracle from half-A / half-B future reads),
FBR_W (random), FBX_W (full-read oracle, reference) - all four share ONE per-head energy budget (share=True) - and FBF (full in-codec fold)."""
import json, copy
for S in 'TS':
    for i in range(4):
        d = json.load(open(f'specs/fm{S}_{i}.json')); rows = []
        for r in d['rows']:
            a = r['meta']['arm']
            if a in ('R0', 'FBXw_W', 'FBV_W'): continue
            base = copy.deepcopy(r)
            def put(x, arm, cfg):
                x['rid'] = x['rid'].split('m_')[0] + 'c_' + arm; x['group'] = x['group'].replace('fm', 'fc'); x['meta']['arm'] = arm
                if x.get('klref'): x['klref'] = x['klref'].replace('m_', 'c_')
                if cfg is not None: x['arm'] = cfg
                rows.append(x)
            if a in ('EX', 'FBZ', 'FBX_W', 'FBR_W'): put(base, a, None)
            if a == 'FBX_W':
                for kd in ('XA', 'XB'):
                    x = copy.deepcopy(r); c = dict(x['arm']); c['kind'] = kd; put(x, f'FB{kd}_W', c)
                x = copy.deepcopy(r); c = dict(kind='F', layers=r['arm']['layers'], t0=r['arm']['t0'], nw=r['arm']['nw'], fold=True); put(x, 'FBF', c)
        d['rows'] = rows; json.dump(d, open(f'specs/fc{S}_{i}.json', 'w'))
        print(S, i, len(rows), sorted({x['meta']['arm'] for x in rows}))
