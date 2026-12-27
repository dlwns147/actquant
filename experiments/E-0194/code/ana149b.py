import numpy as np,mk149 as M,mk142 as Q
E=M.E;f=lambda n:Q.fit(Q.gram(E+n))[0];z=np.load(M.CO+'U8a_cmp.npz');n,m,u=f('s149ln'),f('s149lm'),f('s142lu')
for h in((0,21),(6,30),(0,31),(12,20),(8,28)):
    print(h,'target',z['target'][h].round(3),'raw',z['raw'][h].round(3),'law8',z['law8'][h].round(3),'const',[float(z[k][h].round(3)) for k in('ah','bh','ch')],'ph',float(z['ph'][h]),'A2 now',n[h].round(3),'8bit now',m[h].round(3))
    for q in('s149ln','s149lm'):
        G=Q.gram(E+q);print('   ',q,'a per text',np.round([Q.fit(G[t:t+1])[0][h][0] for t in range(16)],2).tolist(),'old content energy per text',np.array2string(G[:,h[0],h[1],0,0],precision=1))
d=np.abs(z['raw'][...,0]-n[...,0]);print('A2 law, earlier text set against now: sum |a diff|',d.sum(),'largest',[(tuple(map(int,divmod(int(i),32))),d.ravel()[i].round(3)) for i in np.argsort(-d.ravel())[:6]])
