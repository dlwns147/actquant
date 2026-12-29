"""mk273.py (host): step 273 (review 1229-2145, D1 D2 D3): is there room left in X's queue at the level of heads, on the 100 counter texts, settled caps (H .50, K .60)?
 Xa Xd Xe   X with the KV prices x .25, 4, 8 (cap .50): state kept longer / KV kept longer; same solver, menu, codec, cap, reach. A DIAGNOSIS of the exchange between the two memories, not a candidate method
 XsH XsK    X's own cuts, times and bytes with the 64 KV units shuffled, K among K, V among V (seed 2730); state cuts untouched
FROZEN before any output (grade273.py):
 1 new recall errors a 100 matched accesses (pair269.py's rule), arm - X: cap .50 lines 261 to 375, cap .60 lines 215 to 405; M = 1.0 a 100      2 right % of the 420 lines beside, with missing lines and tokens
 exchange  ROOM if an arm has 1 <= -1.0 with the 98.3 % upper end < 0 and its right % is not shown lower; then the rate is to be derived without labels and tested on N4 / N8. CLOSED if every arm's 98.3 % lower end > -1.0 ; else OPEN, told so
 KV ranking CARRIES CONTENT if shuffled - X has 97.5 % lower end > 0 at .50 or .60. NO MORE THAN BYTES if both upper ends < 1.0 ; else OPEN
Forecast (lead, 22:1x): Xa a little worse (0 to +1), Xd 0 to -.5, Xe about 0 with more missing lines (state at 3.3 bits); shuffled KV worse by .5 to 1.5 at .60, less at .50 where all KV ends at 2 bit"""
import json,os,numpy as np,sched179 as S,mk179 as K9
from verify179 import walk
SP=K9.SP+'/';H=os.path.dirname(os.path.abspath(__file__));J=lambda t:json.loads(json.dumps(t))
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(H+'/cells_all.npz',[]);g=np.random.default_rng(2730);Q=np.r_[g.permutation(32),32+g.permutation(32)]
for c,arms in(('H',(('a',.25),('d',4),('e',8),('sH',None))),('K',(('sK',None),))):
    d=json.load(open(SP+f'q179t69X{c}.json'));M=d['rows'][0]['meta']['M'];p=len(d['rows'][0]['prompt_ids']);assert all(r['meta']['M']==M and len(r['prompt_ids'])==p for r in d['rows'])
    E0,e0=S.solve('Q',M,p,12288,st,kv,m,0);assert J(S.table(E0,'Q'))==d['rows'][0]['meta']['tab'];y0=walk(J(S.table(E0,'Q')),p,p+12288,M,every=False)
    for a,lam in arms:
        if lam: E,e=S.solve('Q',M,p,12288,st,kv*lam,m,0)
        else: E,e=[(n,k,int(Q[i]) if k=='k' else i,w) for n,k,i,w in E0],e0
        assert e==e0;t=J(S.table(E,'Q'));y=walk(t,p,p+12288,M,every=False);assert max(y)==max(y0) and (lam or {n:v[1] for n,v in y.items()}=={n:v[1] for n,v in y0.items()});L=[]
        F=lambda E:S.rates(E,p,12288,st,kv).sum(0)[:min(e-p,7031)].sum()
        for r in d['rows']: r=J(r);r['rid']=r['rid'].rsplit('_',1)[0]+'_79t73X'+a;r['meta'].update(arm='d79t73X'+a,label='step273',tab=t);L.append(r)
        o=SP+f'q179t73X{a}.json';u=json.dumps(dict({k:v for k,v in d.items() if k!='rows'},rows=L));assert not os.path.exists(o) or open(o).read()==u,o;open(o,'w').write(u);print(o.split('/')[-1],'holds',e-p,'X price forecast nats %.1f against X %.1f'%(F(E),F(E0)))
