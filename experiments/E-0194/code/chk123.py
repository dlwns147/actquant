"""chk123.py (host): p123 point 2: which heads stand at 2 bit when the first answer token is written, in the 'before' arms (x, e) and the 'after' arm (z)"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';SL={int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162']}
for c in('zb60','xb60','zb50','xb50','ec50'):
    O={}
    for z in '01':
        for r in json.load(open(SP+c+z+'.json'))['rows']:
            e=len(r['prompt_ids'])+len(r['hist']);w=[8]*768
            for n,v in r['meta']['tab']:
                if n<=e:
                    for b,_,g in v.get('v',[]):
                        for h in g: w[h]=b
            two={h for h in range(768) if w[h]==2};O.setdefault(r['meta']['task'],[]).append((len(two),len(two&SL),len([h for h in SL if w[h]==3])))
    for t,v in O.items(): v=np.array(v);print(c,t,len(v),'| texts with any 2-bit head',(v[:,0]>0).sum(),'median heads',np.median(v[:,0]),'max',v[:,0].max(),'| with slow ones',(v[:,1]>0).sum(),'median of 162',np.median(v[:,1]),'max',v[:,1].max())
