"""closed228.py (host): every fork of steps 215 to 225 read again with the main table's rule: right = graded right AND ended AND the thinking was closed (partner p111). Same texts, no new run"""
import json,glob,collections,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';D={}
for f in sorted(glob.glob(B+'side_cal_*.json'))+[B+'side_2%d.json'%k for k in(15,17,18,19,20,21,22)]:
    try: d=json.load(open(f))
    except FileNotFoundError: continue
    v=next(iter(d.values()))
    if not isinstance(v,dict) or 'closed' not in v: print('no closed field',f.split('/')[-1],list(v)[:8] if isinstance(v,dict) else type(v));continue
    D.update(d)
S=collections.defaultdict(dict)
for k,v in D.items(): a,i=k.split('|');S[a[:-1],v['task']][i,a[-1]]=v
rg=np.random.default_rng(228)
def cmp(a,b,t):
    X,Y=S[a,t],S[b,t];I=sorted({i for i,_ in X}&{i for i,_ in Y});q=lambda Z,i,c:[z['right']*(z['closed'] if c else 1) for s in '12' if (z:=Z.get((i,s)))]
    o=[]
    for c in(0,1):
        d=np.array([100*(np.mean(q(X,i,c))-np.mean(q(Y,i,c))) for i in I]);b_=d[rg.integers(0,len(d),(4000,len(d)))].mean(1);o.append('%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(b_,[2.5,97.5])))
    return ' -> '.join(o)
for (a,t),X in sorted(S.items()):
    n=sum(x['right']>0 and not x['closed'] for x in X.values());r='hR' if a[0]=='h' else 'fN' if ('fN',t) in S else None
    print(a,t,len(X),'right %.1f -> %.1f'%(100*np.mean([x['right'] for x in X.values()]),100*np.mean([x['right']*x['closed'] for x in X.values()])),'not closed but counted',n,('| minus '+r+': '+cmp(a,r,t)) if r and r!=a and (r,t) in S else '')
