"""E-0168 p3 B1: forced prefixes = the 8 WikiText streams of E-0154 (16,384 tokens each; no overlap with the 32 Eq. 8 calibration windows of calib152, checked).
Writes traces/items in the format of strided128_p155.py (RAW prompt mode: prompt = first 16 tokens, forced text = the other 16,368)."""
import json, hashlib, torch, os
B = '/SSD/actquant_rloop/E-0168/p3/b1'; os.makedirs(B + '/data', exist_ok=True)
d = json.load(open('/SSD/actquant_rloop/E-0154/streams/streams.json')); tr = []; it = []; meta = []
for s in d['streams']:
    x = torch.load('/SSD/actquant_rloop/E-0154/streams/stream%d.pt' % s['k'], weights_only=False); ids = [int(v) for v in x['ids']][:16384]; assert len(ids) == 16384
    ov = [e for e in d['eq8_starts'] if e < s['start'] + 16384 and s['start'] < e + 2048]; assert not ov
    tr.append(dict(id='wt%d' % s['k'], n_in=16, gen_ids=ids[16:])); it.append(dict(id='wt%d' % s['k'], prompt_ids=ids[:16]))
    meta.append(dict(id='wt%d' % s['k'], start=s['start'], ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
json.dump(tr, open(B + '/data/wt_traces.json', 'w')); json.dump(it, open(B + '/data/wt_items.json', 'w')); json.dump(list(range(len(tr))), open(B + '/data/sub8.json', 'w'))
s = json.dumps(dict(streams=meta, source='E-0154 streams, no overlap with calib152 eq8_starts windows (2048 tokens)'), indent=1, sort_keys=True); open(B + '/data/wt_manifest.json', 'w').write(s); print(hashlib.sha256(s.encode()).hexdigest())
