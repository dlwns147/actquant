"""ratio317.py (host): owed 14. Do the cheap whole-state runs (step 317 a, all 768 heads at one (bits, period), sched317.MEAS + the 6-bit controls) give back arm C2's ratios (sum of the pricing runs), and does the queue made from them differ? No KL read"""
import numpy as np,sched317 as Z,sched179 as S
z=np.load('../pair_price.npz');d,kv=z['d'],z['kv'];m=S.menu('cells_all.npz',[]);I,S1,_=Z.raw();v=np.maximum(I.mean((0,1)),(S1**2).mean((0,1)));a8=(v/2/2048)[:,4,3][:,None,None];v[720]=0;R=v.sum(0)/v.sum(0)[:,3:]
z6=np.concatenate([np.load(S.O+f'm294_c19_{p}.npz')['kl'][:,0] for p in('0-4','4-8')]).mean(0)/2.048;Z.MEAS.update({(6,2):z6[0],(6,4):z6[1],(6,9):z6[2]});W=S.W
Rm=np.array([[Z.MEAS.get((w,P),np.nan)/Z.MEAS[w,9] for P in Z.PS] for w in W]);print('pricing runs\n',R.round(2),'\nwhole state\n',Rm.round(2))
Rm[W.index(2),1]=Rm[W.index(2),2]*(R[W.index(2),1]/R[W.index(2),2]) if np.isnan(Rm[W.index(2),1]) else Rm[W.index(2),1]
for i in range(5):      # period 4 and 2 at 8 bit were not run whole: law period^-.5 between the two ends
    for k in(1,2):
        if np.isnan(Rm[i,k]): Rm[i,k]=(9/Z.PS[k])**(np.log(Rm[i,0])/np.log(9)) if np.isfinite(Rm[i,0]) else R[i,k]
Rm[:,0]=np.where(np.isnan(Rm[:,0]),R[:,0],Rm[:,0])
def cost(R): c=(d[:,:,3][:,:,None]+a8)*R[None];return np.maximum(c-c[:,4:,3:],0)
def at(E,n):
    s=np.full((768,2),(4,3))
    for t,k,h,x in E:
        if t<=n and k=='s': s[h]=x
    return s
for k,r in(('N4',.5),('N8',.5),('N4',.6)):
    T=S.LIM[k];M=S.cap(r,k,400)-Z.CNT;o={}
    for nm,c in(('P1+',d),('C2',cost(R)),('Cw',cost(Rm))): E,e=Z.solve(M,400,T,c,kv,m,(1,2,3));o[nm]=(E,e,Z.kl(E,400,T,d,kv)[:,:min(e-400,T)].sum())
    n=o['P1+'][1]-128;print(k,r,{a:(b[1]-400,round(float(b[2]),3)) for a,b in o.items()},'nats by the head prices; heads off C2 (Cw):',int((at(o['Cw'][0],n)!=at(o['C2'][0],n)).any(1).sum()))
