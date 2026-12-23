import sys,glob,numpy as np
sys.path.insert(0,'experiments/E-0191/code'); import mkcmp
F=sorted(glob.glob('experiments/E-0192/loss3b_c*.npz')); z=[np.load(f) for f in F]; G=sum(x['G'] for x in z); P=sum(x['Gp'] for x in z); b=z[0]['bits']; p=z[0]['plan']; m,o=mkcmp.fit(G); q,o2=mkcmp.fit(P); rk=lambda v:np.argsort(np.argsort(v))
print(len(F),'histories pooled')
for n in ('W5S','HX1017','DB7'):
    for w in (2,3,4):
        i=(p==n)&(b==w)&o&o2; print(n,w,int(i.sum()),*[f'{k}: {np.median(m[i,j]):.3f} pred {np.median(q[i,j]):.3f} |err| {np.median(abs(m[i,j]-q[i,j])):.3f} r {np.corrcoef(rk(m[i,j]),rk(q[i,j]))[0,1]:.2f}' for j,k in ((1,'b'),(2,'c'))])
# partner p3: the frozen target (loss of the total change) for the two hypotheses apart: gauss = rms change and rms step only; element = each change on its own local step
def tot(c,G): d,e,x=G[:,1,1],G[:,2,2],G[:,1,2]; return (c[:,1]*(d+x)+c[:,2]*(e+x))/(d+e+2*x)
U=[x['G'][:,1,1]+x['G'][:,2,2]+2*x['G'][:,1,2] for x in z]; ga=sum(x['ga']*u for x,u in zip(z,U))/sum(U); T=tot(m,G); E=tot(q,G)
for n in ('W5S','HX1017','DB7'):
    for w in (2,3,4):
        i=(p==n)&(b==w)&o&o2; f=lambda v:f'{np.median(v[i]):.3f} |err| {np.median(abs(v[i]-T[i])):.3f} r {np.corrcoef(rk(v[i]),rk(T[i]))[0,1]:.2f} {"PASS" if np.median(abs(v[i]-T[i]))<=.1 and np.corrcoef(rk(v[i]),rk(T[i]))[0,1]>=.8 else "no"}'; print('total change',n,w,f'measured {np.median(T[i]):.3f} | element',f(E),'| gauss',f(ga))
