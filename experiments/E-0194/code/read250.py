"""read250.py (host): step 250 (x: rise at the block boundary before </think>) by the frozen rule of mk250.py; same thinking, seeds as step 248 (z). Totals = re-answered texts + XC's own result elsewhere; bootstrap over items; kinds of failure of closed puzzles"""
import json,collections,numpy as np
s=open('read245.py').read();i=s.index('K={};G={}');exec(s[:i]);R=B+'results/side_';J=lambda n:json.load(open(R+n+'.json'));tot=collections.Counter()
def tabl(a,b): return {k:(float(v['right']),v['task']) for k,v in J(f'q179{b}{a}')['rows'].items()}
for q in('b60','b50'):
    base=tabl('XC',q);A={'X':tabl('X',q),'XW':tabl('XW',q),'XF3':tabl('XF3',q)}
    for n,c,w in(('labelled, rise after','y','XW'),('no labels, rise after','z','XC'),('no labels, rise before','x','XC')):
        W=tabl(w,q);Y={k.split('|')[1]:float(v['right']) for k,v in J(f'246_{c}{q}').items()};A[n]={k:(Y.get(k,v[0]),v[1]) for k,v in W.items()}
        if c in 'zx':
            C=collections.Counter()
            for z in '01':
                E={x['rid']:x for x in json.load(open(SP+f'q179c50V_{c}{q}{z}.json'))['rows']}
                for l in open(B+f'q179c50V_{c}{q}{z}.jsonl'):
                    x=json.loads(l);m=E[x['rid']]['meta']
                    if m['task']!='zebra': continue
                    g=m['gold'];g=eval(g) if isinstance(g,str) else g;C[kind(x,g)]+=1
            print(q,n,'closed puzzles',sum(C.values()),dict(C));tot[c]+=C['noparse'];tot[c+'n']+=sum(C.values())
    A['choice by prompt (XW maths, XF3 puzzles)']={k:(A['XW'] if v[1]=='math' else A['XF3'])[k] for k,v in base.items()}
    I=sorted({k.split('#')[0] for k in base});tk=np.array([base[i+'#1'][1] for i in I]);M={a:np.array([(v[i+'#1'][0]+v[i+'#2'][0])*50 for i in I]) for a,v in A.items()};G=np.random.default_rng(250).integers(0,len(I),(10000,len(I)))
    for a,v in M.items(): print(f'  {a:44} {v.mean():5.1f} | maths {v[tk=="math"].mean():5.1f} | puzzles {v[tk=="zebra"].mean():5.1f}')
    x=M['no labels, rise before']
    for a,v in M.items():
        if v is x: continue
        d=x-v;b=d[G].mean(1);z=d[tk=='zebra'];zb=z[np.random.default_rng(1).integers(0,len(z),(10000,len(z)))].mean(1);print(f'    before - {a:44} {d.mean():+.1f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}] | puzzles {z.mean():+.1f} [{np.percentile(zb,2.5):.1f}, {np.percentile(zb,97.5):.1f}]')
print('unparsable, pooled: after %.1f %%, before %.1f %%'%(100*tot['z']/tot['zn'],100*tot['x']/tot['xn']))
