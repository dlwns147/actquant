"""E-0128 p34 prep (gs15, cwd E-0128): sub_w16.json = indices into traces_w16.json of the sub40 cost traces (same item ids as p29 step 4) that finished with W16; shards p34/shards/sNN.txt = p9 shards without KV units (U_base + state units)."""
import json, os
tr6 = json.load(open('p6/traces118p6.json')); ids40 = [tr6[i]['id'] for i in json.load(open('sub40.json'))]
t = json.load(open('p34/traces_w16.json')); pos = {x['id']: i for i, x in enumerate(t)}
sub = [pos[i] for i in ids40 if i in pos]; json.dump(sub, open('p34/sub_w16.json', 'w')); print('sub40 ids', len(ids40), 'finished with W16', len(sub), 'dropped', [i for i in ids40 if i not in pos])
os.makedirs('p34/shards', exist_ok=True); n = 0
for f in sorted(os.listdir('p9/shards')):
    L = [l.strip() for l in open('p9/shards/' + f) if l.strip() and not l.startswith('U_kv_')]; open('p34/shards/' + f, 'w').write('\n'.join(L) + '\n'); n += len(L); print(f, len(L))
print('cells total', n)
