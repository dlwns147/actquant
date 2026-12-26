"""mk198e.py: step 1d, end rule of E-0197 (mk197.py force, e35): natural texts that ended inside the thinking: the end token becomes </think>, then free to 8,192. One batch E4_0 of both seeds, padded with copies to the natural batch size"""
import json, mk198 as K
R = []
for s in 'ab':
    for k in range(4):
        J = {x['group']: x for x in json.load(open(K.S + f'N4{s}_{k}.json'))['rows']}; G = [json.loads(l) for l in open(K.A + f'E-0198/out/N4{s}_{k}.jsonl')]; assert {r['group'] for r in G} == set(J) and len(G) == len(J); mf = len(J)
        for r in G:
            x = J[r['group']]; h = list(r['gen']); assert r['seed'] == x['seed'] and (r['stopped'] or len(h) == 8192), r['rid']
            if r['stopped'] and K.TE not in h: assert h[-1] in (248046, 248044); h[-1] = K.TE; R.append(dict(x, rid=x['group'] + '_N4' + s + 'e', hist=h, t_b=len(h), after='free', meta=dict(x['meta'], t0=len(h) - 1)))
print(len(R), [(r['rid'], len(r['hist'])) for r in R]); n = len(R); R += [dict(R[i % n], rid=R[i % n]['rid'] + f'#pad{i}') for i in range(61 - n)]; json.dump(dict(plan='HX1017', cmp='HX1017_u2', rows=R), open(K.S + 'E4_0.json', 'w'))
