import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/'; import importlib.util,sys
sys.argv=['x']; sp=importlib.util.spec_from_file_location('m','experiments/E-0191/code/mklin.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
for p in ('HX1017','DB7','W5S'):
    z=np.load(D+f'rep/vsp_{p}.jsonl.gain.npz'); g=z['gram'].astype(float); G=g.sum(0); T=z['qe'].astype(float).sum(0)[...,6]; o=G[...,0,0]/T; co,_=m.fit(G); h=[m.fit(g[i::2].sum(0))[0] for i in (0,1)]
    # own decay of M0 per write: <M0,D>/<M0,M0> ; net factor on stored content
    dec=G[...,0,1]/G[...,0,0]; net=co[...,0]+(1+co[...,1])*dec
    for n,k in (('all',o>-1),('M0/T energy >= .5',o>=.5)): print(p,n,int(k.sum()),'halves r a b c',[round(float(np.corrcoef(h[0][...,i][k],h[1][...,i][k])[0,1]),3) for i in range(3)])
    q=np.argwhere(co[...,0]>5e-4); print('  a>5e-4:',[(f'{l}.{x}',round(float(o[l,x]),3),round(float(co[l,x,0]),4),round(float(dec[l,x]),4),round(float(net[l,x]),4)) for l,x in q]); print('  net factor > 0:',[(f'{l}.{x}',round(float(net[l,x]),5),round(float(o[l,x]),2)) for l,x in np.argwhere(net>0)][:20])
