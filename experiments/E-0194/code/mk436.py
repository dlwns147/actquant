"""mk436.py (host; step 436, round i55): specs rq436_0..3 = texts of rq430_0..7 (exact-state texts of step 429: 48 puzzles, 24 maths), the first 24 with at least 4,096 new tokens of each of puzzles / maths 16 + 8, first 8,192 tokens, 6 a card; rq436s = one text, 600 tokens. The texts are items whose answers are on file: this is a test of a CAUSE, no score is fitted on them"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';Z=[json.load(open(S+f'rq430_{i}.json')) for i in range(8)];R=[r for z in Z for r in z['rows'] if len(r['gen'])>=4096];P=[r for r in R if r['task']!='math'][:16];M=[r for r in R if r['task']=='math'][:8];print(len(P),len(M));assert len(P)==16 and len(M)==8
f=lambda T,x:dict(model=Z[0]['model'],T=T,rule='mk436.py',rows=x)
for n,o in {**{f'rq436_{i}':f(8192,P[i::4]+M[i::4]) for i in range(4)},'rq436s':f(600,P[:1])}.items(): json.dump(o,open(S+n+'.json','x'));print(n,len(o['rows']))
