"""loose304.py: step 304 graded again with every surface slip of a line forgiven (post hoc): a required line k counts when ANY written line starting with k and naming the right letter (either case) ends its first equation in the true value"""
import re,numpy as np,grade304 as g,json,inspect,mk268 as M
print(inspect.getsource(M.gold)[:600]);P=re.compile(r'^\s*(\d+)\s*\.?\s*([A-Za-z])\s*:?\s*(-?\d+)\s*([+\-−])\s*(\d+)\s*=\D{0,4}?\s*(-?\d+)')
R={}
for a in('XZ','XL','FL'):
    o=np.zeros((100,720),bool)
    for l in open(g.G.D+f'E-0194/b/q179t69{a}.jsonl'):
        r=json.loads(l);i=int(r['group'].split('_')[1]);gold=[P.match(x) for x in M.gold(*g.I[i]).split('\n') if P.match(x)];assert len(gold)==720,len(gold)
        W={}
        for x in g.T.decode(r['gen']).split('\n'):
            m=P.match(x)
            if m: W.setdefault(int(m[1]),(m[2].upper(),int(m[6])))
        o[i]=[W.get(k+1)==(q[2],int(q[6])) for k,q in enumerate(gold)]
    R[a]=100*o.mean(1);print(a,'strict %.1f forgiving %.1f'%(g.right(a).mean(),R[a].mean()))
for a,b in(('FL','XL'),('XZ','XL'),('FL','XZ')): print(a,'-',b,'forgiving',g.ci(R[a]-R[b]))
