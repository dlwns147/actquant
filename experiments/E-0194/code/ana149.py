"""ana149.py (container, CPU): where S149's law check fails: per head a, b, c of the four measured laws (f, n = A2 with / without the loss; g, m = 8 bit with A2's constants) and of the plain 8-bit state (s142lu); noise floor from halves of the 16 texts if the gram allows"""
import numpy as np,mk149 as M,mk142 as Q
E=M.E;f=lambda n:Q.fit(Q.gram(E+n))[0];L={k:f('s149l'+k) for k in'fngm'};u=f('s142lu');x=np.load(M.CO+'RES78.npz')['A2F'];z=np.load(M.CO+'U8a_cmp.npz');print({k:z[k].shape for k in z.files})
G=Q.gram(E+'s149lg');print('gram',type(G),getattr(G,'shape',None))
for w,a,b in(('on','g','f'),('off','m','n')):
    d=L[a]-L[b];A=np.abs(d[...,0]).ravel();o=np.argsort(-A)[:12];print(w,'sum',A.sum().round(3),'top 1/5/20/50:',[A[np.argsort(-A)[:k]].sum().round(3) for k in(1,5,20,50)])
    for i in o: l,h=divmod(int(i),32);print(f'  ({l},{h}) x {x[l,h]:.4f} | a: 8bit {L[a][l,h,0]:.4f} A2 {L[b][l,h,0]:.4f} plain8 {u[l,h,0]:.4f} | b {L[a][l,h,1]:.4f}/{L[b][l,h,1]:.4f} c {L[a][l,h,2]:.4f}/{L[b][l,h,2]:.4f}')
    for k,n in((1,'b'),(2,'c')):
        y=d[...,k];Y=np.abs(y).ravel();j=np.argsort(-Y)[:8];print(' ',n,'median',np.median(Y).round(4),'mean',y.mean().round(4),'mean without the 20 largest',np.delete(y.ravel(),np.argsort(-Y)[:20]).mean().round(4),'where x<0',y[x<0].mean().round(4),(x<0).sum(),'elsewhere',y[x>=0].mean().round(4),'largest',[(tuple(map(int,divmod(int(i),32))),y.ravel()[i].round(3)) for i in j])
        print('   own values: 8 bit mean',L[a][...,k].mean().round(4),'A2',L[b][...,k].mean().round(4),'| where x<0',L[a][...,k][x<0].mean().round(4),L[b][...,k][x<0].mean().round(4))
