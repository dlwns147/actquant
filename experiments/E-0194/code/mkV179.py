"""mkV179.py (host): q179a60V0, 1 = arm U of N4 at .60 with the least-loss uniform cell that reaches the full 5,120 tokens (KV 2 + state 4 bit); U's 6 bit stops up to 128 tokens early (partner p93)"""
import json,sys,mk179 as K
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/' if len(sys.argv)<2 else sys.argv[1]
for i in '01':
    d=json.load(open(S+f'q179a60U{i}.json'));assert d['uni']==dict(b=6,kv=2,ef=0),d['uni'];d['uni']['b']=4
    for r in d['rows']:
        m=r['meta'];assert m['state']==K.US(6) and '_79a60U' in r['rid'];r['rid']=r['rid'].replace('_79a60U','_79a60V');m['state']=K.US(4);m['arm']=m['arm'].replace('a60U','a60V')
        assert max(K.walk(r,len(r['prompt_ids'])+r['n_end']))>=len(r['prompt_ids'])+r['n_end'],r['rid']
    f=S+f'q179a60V{i}.json';open(f,'x').write(json.dumps(d));print(f,len(d['rows']),d['uni'],K.US(4),{k:v for k,v in d.items() if k!='rows'})
