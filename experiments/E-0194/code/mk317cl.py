"""mk317cl.py (host), made 12-31 00:05 after the RATIOS of c23 were seen, before any KL of Cw or Cl: arm Cl = mk317cw.py with NO period measured at all: ratio = (9 / P)^.5 at every width (2.12, 1.50; whole-state runs 2.03 to 2.42, 1.33 to 1.62). Same frozen rule, Cl in the place of Cw (HOLD = the period needs no run, only the 8-slot head prices) -> plansc25.npz. Below: mk317cw.py.
 Cw = arm C2 with period ratios from WHOLE-STATE runs alone (all heads at one (bits, period): step 317 a + c19 + c23; none borrowed from the pricing runs, none by a power law). Base = the 8-slot head prices of the 16 pricing texts, as C2. Same cells, caps, tokens, texts (16 to 32) as mk317h.py -> plansc25.npz
Stops if 2 bit P 9 does not repeat step 317 a within 2 %.
FROZEN before any KL of it, end plans: CHEAP RATIOS HOLD if Cw / C2 <= 1.02 at N4 .50 AND N8 .50 with upper ends <= 1.05; DO NOT HOLD if a lower end > 1.02; else OPEN. Cw / P1+ told. Only HOLD allows the sentence 'periods need n whole-state runs, not head prices at every period'"""
import numpy as np,sched317 as Z,sched179 as S
src=open('mk317h.py').read();exec(src[src.index('z=np.load'):src.index("for k,r in(('N4'")])
I,S1,ids=Z.raw();v=np.maximum(I.mean((0,1)),(S1**2).mean((0,1)));a8=(v/2/2048)[:,4,3][:,None,None];v[720]=0;Rp=v.sum(0)/v.sum(0)[:,3:]
ld=lambda t:np.concatenate([np.load(S.O+f'm294_{t}_{x}.npz')['kl'][:,0] for x in('0-4','4-8')]).mean(0)/2.048
m6,m2=ld('c19'),ld('c23');MS=dict(Z.MEAS);print('2 bit P9 again %.1f, on file %.1f'%(m2[1],MS[2,9]));assert abs(m2[1]/MS[2,9]-1)<.02
MS.update({(6,2):m6[0],(6,4):m6[1],(6,9):m6[2],(2,2):m2[0],(2,9):m2[1],(8,2):m2[2],(8,4):m2[3]});W=S.W;R=np.array([[MS.get((w,P),np.nan)/MS[w,9] for P in Z.PS] for w in W]);R[:,0]=1e3      # period 1 (0 slots) is not allowed in these arms
print('widths',W,'periods',Z.PS,'\npricing runs\n',Rp.round(2),'\nwhole state\n',R.round(2));assert np.isfinite(R).all()
R=np.repeat(np.sqrt(9/np.array(Z.PS,float))[None],5,0);R[:,0]=1e3;print('law',R[0].round(2))
def cost(R): c=(d[:,:,3][:,:,None]+a8)*R[None];return np.maximum(c-c[:,4:,3:],0)
c2,cw=cost(Rp),cost(R);z1=np.load('../plansc21.npz');old={str(n):(z1['s'][i],z1['q'][i]) for i,n in enumerate(z1['names'])}
for k,r in(('N4',.5),('N8',.5)):
    T=S.LIM[k];M=S.cap(r,k,p)-Z.CNT;n0=next(int(x.split()[2]) for x in old if x.startswith(f'{k}_50 end') and x.endswith(' C2'))+p;Y,y1=Z.solve(M,p,T,cw,kv,m,(1,2,3));assert y1>=n0,('does not reach the token',y1,n0);y=at(Y,n0);assert by(*y,n0)<=M
    N.append(f'{k}_50 end {n0-p} Cl');A.append(np.array(S.W)[y[0][:,0]]);Q.append(np.array(Z.PS)[y[0][:,1]]);K.append(y[1]);o=old[N[-1][:-2]+'C2'];print(N[-1],'reach',y1-p,'heads whose format differs from C2',int(((A[-1]!=o[0])|(Q[-1]!=o[1])).sum()),'mean bits %.2f slots %.2f'%(A[-1].mean(),(Q[-1]-1).mean()))
np.savez(open('../plansc25.npz','xb'),names=np.array(N),s=np.array(A).astype(np.int8),k=np.array(K),q=np.array(Q),g=np.zeros((len(N),768),int))
