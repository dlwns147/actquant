"""mk430.py [write] (host; step 430, round i50): specs for hy430.py: first draw of the exact-state arm of step 429 (Ye0), texts of at least 2,048 new tokens, 48 puzzles + 24 maths in file order, first 8,192 new tokens; rq430_0..7 = 6 + 3 texts a card, rq430s = one puzzle, 600 tokens. Reading frozen in read430.py"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';J=json.load(open(D+'E-0191/specs/rq417_0.json'));X=dict(p=[],m=[])
for l in open(D+'E-0194/b/q179u50Ye0.jsonl'):
    r=json.loads(l)
    if r['rid'].startswith('c9r') or len(r['gen'])<2048: continue
    X['m' if r['meta']['task']=='math' else 'p'].append(dict(rid=r['rid'],task=r['meta']['task'],prompt_ids=r['prompt_ids'],gen=r['gen'][:8192]))
print({k:len(v) for k,v in X.items()});P,M=X['p'][:48],X['m'][:24];assert len(P)==48 and len(M)==24
S={f'rq430_{i}':dict(model=J['model'],T=8192,rule='mk430.py',rows=P[i::8]+M[i::8]) for i in range(8)};S['rq430s']=dict(model=J['model'],T=600,rule='mk430.py',rows=[P[0]])
for n,s in S.items(): print(n,[(r['rid'],len(r['gen'])) for r in s['rows']][:3],sum(min(s['T'],len(r['gen'])) for r in s['rows']));'write' in sys.argv and json.dump(s,open(D+f'E-0191/specs/{n}.json','x'))
