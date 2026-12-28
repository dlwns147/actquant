"""mk240.py (host): step 240 (a): ON-PATH masks. The 80 calibration texts of step 236a, 5 a batch x 19 rows (R + 18), specs q179c50V_p1 .. p16 (k235.sh). A row = the plan that is greedy (damage a byte, convex hull) under X's price with random factors: increments ^ alpha (U(.5, 1)) x exp(s_h N a head and width + s_l N a layer and width), s_h ~ U(0, 2), s_l ~ U(0, 1), at a budget F ~ U(.5, 8.7) MB of state; in half of the rows KV units too, the same way (alpha, s_h on X's KV prices), the number of single steps U(0, 128)
FROZEN 12-29 03:2x: fit240.py fits 236a and 240a together (texts left out choose the form). TEST (240 b, mk240b.py): 40 texts of step 235 not in 236b, 2, 4, 6, 8 MB and the queues' states of N8 at cap .50 and .60 (at the end and half way): KEPT if paired KL against X is lower by >= 15 % (interval below 0) at two or more of {6 MB, 8 MB, end .50, end .60} and not higher by more than 10 % anywhere the plan costs more than 20 nats; DEAD otherwise, no third fit. Then answers: N8 .50 and .60 against X, dead below +3 at .50
Forecast (lead): 6 MB -15 %, 8 MB -35 %, end .50 -30 %, 2 and 4 MB level"""
import json,glob,numpy as np,sched179 as S;SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
x,_=S.load(S.O+'p179h_k1');st,kv=map(np.asarray,S.prices(x,np.arange(32)));I=np.log(np.maximum(-np.diff(st,axis=1),1e-10));J=np.log(np.maximum(kv,1e-10));W=np.array(S.W);ok=np.ones(5,bool);rg=np.random.default_rng(240);Bd=S.B
def plan(F,al,sh,sl):
    inc=np.exp(al*I+sh*rg.normal(size=I.shape)+sl*np.repeat(rg.normal(size=(24,4)),32,0));c=np.c_[inc[:,::-1].cumsum(1)[:,::-1],np.zeros(768)];E=[]
    for i in range(768): E+=[((c[i,b]-c[i,a])/(Bd[a]-Bd[b]),n,i,a,b) for n,(a,b) in enumerate(S.hull(c[i],ok))]
    w=np.full(768,4);g=0
    for r,n,i,a,b in sorted(E):
        d=Bd[a]-Bd[b]
        if w[i]==a and g+d<=F: w[i]=b;g+=d
    return W[w],g
if __name__=='__main__':
    sm=[]
    for b in range(1,17):
        d=json.load(open(SP+f'm{b}.json'));T={};R=[]
        for r in d['rows']: T.setdefault(r['group'],{})[int(r['rid'].split('_236r')[1][:-2])]=r
        for q,v in T.items():
            t0=v[1]['meta']['tab'][0][0];last=v[0]['meta']['tab'][-1][0]
            for r in range(19):
                E={}
                if r:
                    F=rg.uniform(.5,8.7)*1e6;w,g=plan(F,rg.uniform(.5,1),rg.uniform(0,2),rg.uniform(0,1));E[t0]=dict(v=[[int(u),8,np.where(w==u)[0].tolist()] for u in(6,4,3,2) if (w==u).any()]);sm.append((g/1e6,w.mean()))
                    if r%2:
                        c=J*rg.uniform(.5,1)+rg.uniform(0,2)*rg.normal(size=J.shape);k=np.full(64,4)
                        for _ in range(rg.integers(0,129)): a=np.where(k==4,c[:,0],np.where(k==3,c[:,1],np.inf));u=int(a.argmin());k[u]-=1
                        if (k<4).any(): E[t0]['l']=[['KV'[u//32],u%32//4,u%4,int(k[u])] for u in range(64) if k[u]<4]
                if not any('l' in e for e in E.values()): E[last]=dict(l=[['K',0,0,3]])
                R.append(dict(v[0],rid=f'{q}_240r{r}#1',meta=dict(v[0]['meta'],tab=[[t,E[t]] for t in sorted(E)],arm=f's240_{r}',by='step 240',ref=int(r==0))))
        json.dump({**{k:v for k,v in d.items() if k!='rows'},'rows':R},open(SP+f'p{b}.json','w'));print(b,len(R),flush=True)
    print('MB freed, mean bit: quantiles',np.quantile(np.array(sm),(0,.25,.5,.75,1),axis=0).round(2).tolist())
