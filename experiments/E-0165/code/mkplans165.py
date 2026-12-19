"""E-0165 p2 step 4: build the whole-plan replay panel: base HX1017 + one plan per pair (donor 3->2, recipient 2->3, same layer, equal bytes). usage: mkplans165.py frozen.json outdir"""
import sys, json, torch, hashlib, os
fr = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
base_f = '/SSD/actquant_rloop/E-0128/p73/conv/plan_HX1017.pt'; d0 = torch.load(base_f, map_location='cpu', weights_only=False); keys = sorted(d0['plan'])
pairs = {}
for p in fr['replay_menu']: pairs['M%d_%d_%d' % tuple(p)] = tuple(p)
if fr['ch_opposing_pair']: pairs['CH%d_%d_%d' % tuple(fr['ch_opposing_pair']['pair'])] = tuple(fr['ch_opposing_pair']['pair'])
for k in ('Eq8', 'Cw', 'MSE', 'Ch'):
    p = fr['best'][k]['pair']; pairs.setdefault('B%s_%d_%d_%d' % ((k,) + tuple(p)), tuple(p))
lines = ['HX1017=%s=6997856' % base_f]; man = {}
for tag, (l, d, r) in pairs.items():
    import copy; d1 = copy.deepcopy(d0); b, w = d1['plan'][keys[l]]; b = b.clone()
    assert int(b[d]) == 3 and int(b[r]) == 2, (tag, int(b[d]), int(b[r])); b[d] = 2; b[r] = 3; d1['plan'][keys[l]] = (b, w)
    f = f'{out}/plan_{tag}.pt'; torch.save(d1, f); h = hashlib.sha256(open(f, 'rb').read()).hexdigest()
    lines.append(f'{tag}={f}=6997856'); man[tag] = dict(pair=[l, d, r], sha256=h)
open(f'{out}/plans.txt', 'w').write('\n'.join(lines) + '\n'); json.dump(man, open(f'{out}/manifest.json', 'w'), indent=1, sort_keys=True); print(len(lines), 'plans'); print(json.dumps(man)[:600])
