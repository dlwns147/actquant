"""mk192.py [SPECDIR COEFDIR] (host): arm D of step 192b from arm G's specs. Constants G79*z_cmp.npz: b, c of U{w}z at each head's width w in wid179g.json, a = 0, prompt scale 1. Specs q179{a,b}{50,60}D{0,1}, q179c50D{0,1}, smoke s179d (from s179f): same items, prompts, seeds, caps, plan, bytes; other: row name, arm, cmp, codec, driver"""
import json,os,sys,io,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';S,K=(sys.argv[1:]+[A+'specs/',A+'out/coef/'])[:2] if len(sys.argv)>1 else (A+'specs/',A+'out/coef/')
W=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/wid179g.json'));U={w:np.load(K+f'U{w}z_cmp.npz') for w in(2,3,4,6,8)};assert all((float(z['kap']),float(z['tau']))==(.5,.05) and not z['ah'].any() for z in U.values())
for n in('G79a50','G79b50','G79c50','G79a60','G79b60'):
    w=np.array(W[n]).reshape(24,32);o=dict(ah=np.zeros((24,32)),kap=.5,tau=.05,plan=n,ph=np.ones((24,32)))
    for k in('bh','ch'):
        o[k]=np.full((24,32),np.nan)
        for v,z in U.items(): o[k][w==v]=z[k][w==v]
        assert np.isfinite(o[k]).all()
    f=K+n+'z_cmp.npz'
    if os.path.exists(f): z=np.load(f);assert all(np.array_equal(z[k],np.asarray(o[k])) for k in o),f
    else: np.savez(f,**o)
    print(n,'constants',{int(v):int((w==v).sum()) for v in np.unique(w)})
for t in [f'q179{c}{{}}{i}' for c in('a50','b50','c50','a60','b60') for i in(0,1)]+['s179{}']:
    q=t[0]=='q';d=json.load(open(S+t.format('G' if q else 'f')+'.json'));assert (d['driver'],d['cmp'],d['codec'],d['kvsign'])==('joint179f','NONE','nearest',1),t
    d.update(driver='joint192',cmp=d['plan']+'z',codec='comp');o,b=('_79'+t[4:7]+'G','_79'+t[4:7]+'D') if q else ('_79f','_79d')
    for r in d['rows']:
        m=r['meta'];assert r['rid'].count(o)==1 and m['j']=='SPs' and m['arm'][-1]==o[-1] and (m['res'],m['gate'])==('NONE',1),(r['rid'],m['arm']);r['rid']=r['rid'].replace(o,b);m['arm']=m['arm'][:-1]+b[-1]
    f=S+t.format('D' if q else 'd')+'.json';x=json.dumps(d)
    if os.path.exists(f) and open(f).read()!=x: sys.exit(f+' is on file with other content: not replaced')
    open(f,'w').write(x);print(os.path.basename(f),len(d['rows']),d['plan'],d['cmp'],d['pb'],'caps',sorted({r['meta']['M'] for r in d['rows']})[:1])
