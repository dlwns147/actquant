"""mk318n.py (host; owed 17): REAL gradual queues of the law-only prices (Cl): d(bits, P) = d(bits, 9) x (9 / P)^.5, base = the 8-slot prices of the 16 pricing texts, zero at (8 bit, P 9), as mk317cl.py -> ../pair_priceL.npz; rows E, R, G as in q179c50V_fQ1..8 + N = the queue by these prices -> q179c50V_fN1..8, ../info318n.json
FROZEN before any output: N / Q total KL to G's end <= 1.02 at N4 .50 AND N8 .50 with upper ends <= 1.05: the method takes the law (no pricing at other periods); a lower end > 1.02: head prices stay; else OPEN. Forecast 1.00, 1.00 (C / Q was 1.024, 1.003)"""
import json,os,numpy as np,mk317e as E,sched317 as Z,sched179 as S
z=np.load('../pair_price.npz');d,kv=z['d'],z['kv'];I,S1,_=Z.raw();v=np.maximum(I.mean((0,1)),(S1**2).mean((0,1)));a8=(v/2/2048)[:,4,3][:,None,None];R=np.repeat(np.sqrt(9/np.array(Z.PS,float))[None],5,0);c=(d[:,:,3][:,:,None]+a8)*R[None];c=np.maximum(c-c[:,4:,3:],0);assert not c[:,4,3].any()
if not os.path.exists('../pair_priceL.npz'): np.savez(open('../pair_priceL.npz','xb'),d=c,kv=kv,periods=np.array(Z.PS))
O7=E.Orders('../pair_priceL.npz',True);J={};I7=json.load(open('../info317e.json'));out=[]
for b in range(1,9):
    D=E.load(f'q179c50V_fQ{b}');O=[]
    for x in D['rows']:
        m=x['meta'];a=m['arm'][5:]
        if a[0] not in 'ERG': continue
        O.append(x);J[x['rid']]=I7[x['rid']]
        if a[0]!='G': continue
        cl=a[1:3];p,L,T=len(x['prompt_ids']),x['n_end'],S.LIM[cl];M=S.cap(.5,cl,p)-E.CNT;last=(p+L-1)//128*128;upto=min(last,p+T);EV,e=O7.new(M,p,T);t=E.with_k(E.table(EV,upto),last);E.check(t,p,min(p+min(L,T),p+L-1),M,e);rid=x['rid'].replace('_300gG','_300gN');J[rid]=[int(min(e-p,L)),t[0][0]-p];O.append(dict(x,rid=rid,meta=dict(m,tab=t,arm='s300gN'+a[1:],by='step 318 n: law (9/P)^.5, pair_priceL.npz',price=O7.sha)))
    out.append((f'q179c50V_fN{b}',dict(D,mf=len(O),rows=O)))
E.fresh([E.path(n) for n,_ in out])
for n,x in out: E.dump(E.path(n),x,False)
json.dump(J,open('../info318n.json','x'));print({k:v for k,v in list(J.items())[2:8]})
