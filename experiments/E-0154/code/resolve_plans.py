"""resolve the 21 locked plans to their plan .pt (s32 path named in the first row of the first job) and check bits == lock bits."""
import json, torch, numpy as np
lock = json.load(open('/SSD/actquant_rloop/E-0154/p3_lock.json')); rule = json.load(open('/SSD/actquant_rloop/E-0154/p4_rule.json'))
out = {}
for pid in rule['plans']:
    P = lock['plans'][pid]; j = P['jobs'][0]; d, arm = j.split('/')
    r = json.loads(open(f'/SSD/actquant_rloop/E-0132/{d}/{arm}_pm.jsonl').readline())
    path = r['s32']; ok = None; wh = None
    if path:
        p = torch.load(path, weights_only=False); keys = sorted(p['plan'])
        bits = np.concatenate([p['plan'][k][0].numpy() for k in keys]).astype(int).tolist()
        ok = bits == P['bits']; wh = hash(tuple(round(float(x), 5) for k in keys for x in p['plan'][k][1].flatten()[:4000].tolist()))
    out[pid] = dict(name=P['name'], path=path, bits_match=ok, kvplan=r.get('kvplan'), kv=r.get('kv'), state=r.get('state'), hist=P['width_hist'])
    print(pid, P['name'], path, ok, r.get('kv'), r.get('kvplan'), P['width_hist'], flush=True)
json.dump(out, open('/SSD/actquant_rloop/E-0154/plans_resolved.json', 'w'), indent=1)
