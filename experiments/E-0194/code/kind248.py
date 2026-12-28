"""kind248.py (host): how closed puzzles fail when the answer is written with raised widths: labelled set (y) against set without labels (z), N8 .60; and the paired difference of the two rules on all 400 texts"""
import json,collections,numpy as np
s=open('read245.py').read();i=s.index('K={};G={}');exec(s[:i])
R=B+'results/side_';J=lambda n:json.load(open(R+n+'.json'))
def grid(x,gd):
    s=T.decode(x['gen'][x['gen'].index(TE)+1:]);return kind(x,gd),s
for c in 'yz':
    C=collections.Counter();th=collections.Counter()
    for z in '01':
        E={x['rid']:x for x in json.load(open(SP+f'q179c50V_{c}b60{z}.json'))['rows']}
        for l in open(B+f'q179c50V_{c}b60{z}.jsonl'):
            x=json.loads(l);m=E[x['rid']]['meta']
            if m['task']!='zebra': continue
            gd=m['gold'];gd=eval(gd) if isinstance(gd,str) else gd;k=kind(x,gd);C[k]+=1
    print({'y':'162 heads (labelled)','z':'573 heads (no labels)'}[c],sum(C.values()),dict(C))
Q={}
for a,b in(('y','XW'),('z','XC')):
    W=J(f'q179b60{b}')['rows'];Y={k.split('|')[1]:v['right'] for k,v in J(f'246_{a}b60').items()};Q[a]={k:float(Y.get(k,v['right'])) for k,v in W.items()};tk={k:v['task'] for k,v in W.items()}
I=sorted({k.split('#')[0] for k in Q['y']});d=np.array([(sum(Q['z'][i+s]-Q['y'][i+s] for s in('#1','#2')))/2*100 for i in I]);b=d[np.random.default_rng(1).integers(0,len(I),(10000,len(I)))].mean(1);print('no labels - labelled %+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(b,[2.5,97.5])))
