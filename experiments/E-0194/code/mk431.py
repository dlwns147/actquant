"""mk431.py [write] (host; step 431, round i51): the texts of step 430 (first 16 puzzles, first 8 maths of its specs), first 6,144 new tokens, at one fixed width each: rq431_B_0, _1 for B = 8 6 4 3 2; rq431s = one puzzle, 300 tokens, 2 bit. Reading frozen in read431.py"""
import json,sys
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';Z=[json.load(open(S+f'rq430_{i}.json')) for i in range(8)];R=[r for z in Z for r in z['rows']];P=[r for r in R if r['task']!='math'][:16];M=[r for r in R if r['task']=='math'][:8];O={}
for b in(8,6,4,3,2):
    for i in(0,1): O[f'rq431_{b}_{i}']=dict(model=Z[0]['model'],T=6144,bits=b,rule='mk431.py',rows=P[i::2]+M[i::2])
O['rq431s']=dict(model=Z[0]['model'],T=300,bits=2,rule='mk431.py',rows=P[:1])
for n,o in O.items(): print(n,len(o['rows']),sum(min(o['T'],len(r['gen'])) for r in o['rows']));'write' in sys.argv and json.dump(o,open(S+n+'.json','x'))
