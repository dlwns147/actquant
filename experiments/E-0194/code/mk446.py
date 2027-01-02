"""mk446.py [write] (host; step 446): specs for hy446.py: rq446_0, _1 = the texts of rq431_8_0, _1 (16 puzzles, 8 maths); rq446c_0, _1 = the first 16 counter texts of q179kr6Oz (nothing lowered) with at least 6,144 new tokens, 8 each; first 6,144 new tokens; 128 reads a text after new token 1,024. rq446s = one puzzle, 300 tokens, 32 reads after token 64"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=D+'E-0191/specs/';Z=[json.load(open(S+f'rq431_8_{i}.json')) for i in(0,1)];C=[]
for l in open(D+'E-0194/b/q179kr6Oz.jsonl'):
    r=json.loads(l)
    if len(r['gen'])>=6144 and len(C)<16: assert r['meta']['task']=='cnt';C.append(dict(rid=r['rid'],task='cnt',prompt_ids=r['prompt_ids'],gen=r['gen'][:6144]))
assert len(C)==16;B=dict(model=Z[0]['model'],rule='mk446.py');O={f'rq446_{i}':dict(B,T=6144,skip=1024,ns=128,rows=Z[i]['rows']) for i in(0,1)};O.update({f'rq446c_{i}':dict(B,T=6144,skip=1024,ns=128,rows=C[i::2]) for i in(0,1)});O['rq446s']=dict(B,T=300,skip=64,ns=32,rows=Z[0]['rows'][:1])
for n,o in O.items(): print(n,len(o['rows']),[r['rid'] for r in o['rows']][:2],sum(len(r['prompt_ids'])+min(o['T'],len(r['gen'])) for r in o['rows']),'tokens');'write' in sys.argv and json.dump(o,open(S+n+'.json','x'))
