"""E-0028 fix round 1: exposure check on the first ten items (together / apart answer-block key range), run before the full panel."""
import json, sys, statistics as st
d, out = sys.argv[1], sys.argv[2]; res = {}
for arm in ['key_rich', 'key_lean']:
    rows = {}
    for l in open(f'{d}/{arm}.jsonl'):
        r = json.loads(l)
        if r.get('j', 99) < 10 and r['layout'] in ('apart', 'together'): rows[(r['item_id'], r['layout'])] = r
    ids = sorted({k[0] for k in rows}); assert len(ids) == 10, (arm, len(ids))
    rat = [rows[(i, 'together')]['ans_block_range_mean'] / rows[(i, 'apart')]['ans_block_range_mean'] for i in ids]
    res[arm] = dict(n=len(rat), mean=st.mean(rat), min=min(rat), max=max(rat), per_item=dict(zip(ids, rat)))
res['meets_2x'] = res['key_lean']['mean'] >= 2; res['below_1p5'] = res['key_lean']['mean'] < 1.5
json.dump(res, open(out, 'w'), indent=1)
print('[e0028_expo10]', json.dumps({k: (v if not isinstance(v, dict) else {x: v[x] for x in ('mean', 'min', 'max')}) for k, v in res.items()}), flush=True)
