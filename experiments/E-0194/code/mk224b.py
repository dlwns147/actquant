"""mk224b.py (host): mk224.py at cap .60, N4 and N8 only (written 12-28 21:2x, before any output of step 224 was read). There X ties PM-KVQ on a GGA+PW state of mean 5 bit (N4 75.2 each; N8 66.5 against 62.0) and its misses are texts still running at the target length.
FROZEN: told beside step 224, whose N8 .50 decides; the row counts as a lead over the mean-5 rival only if XW - H >= +3 with lower end > 0. Forecast: N4 +3, N8 +6 over X, from maths"""
import json,os,inspect,numpy as np,sched179 as S
from verify179 import walk,grid
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=[int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']];assert len(set(W0))==162
t=inspect.getsource(S.solve);a='for i in range(768): upd(i)\n';b='S=float(UB);E=[]\n';assert t.count(a)==1 and t.count(b)==1
t=t.replace(a,'for i in W0: q[i]=len(H[i])\n    '+a).replace(b,"S=float(UB)-len(W0)*(B[4]-B[0]);E=[(p,'s',i,2) for i in W0]\n");g=dict(vars(S));g['W0']=W0;exec(t,g);solve=g['solve']
HERE=os.path.dirname(os.path.abspath(__file__));x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);assert S.B[4]-S.B[0]==19008-7488
med=lambda E,p,c:int(np.median([n-p for n,k,i,w in E if c(k,i,w)] or [-1]));f=np.load(A+'E-0194/feat217.npz');o=np.argsort(f['half'],kind='stable');slow=np.zeros(768,bool);slow[o[384:]]=1;V=set(np.where(slow&(f['x']==3))[0].tolist())
for k,c in (('N4','a'),('N8','b')):
    T=S.LIM[k];R=[]
    for z in '01':
        d=json.load(open(SP+f'q179{c}60X{z}.json'));done={}
        for r in d['rows']:
            p=len(r['prompt_ids']);M=r['meta']['M'];q=r['meta']
            if p not in done:
                E0,e0=S.solve('Q',M,p,T,st,kv,m,0);assert S.table(E0,'Q')==[[n,{k_:[list(v_) for v_ in w_] for k_,w_ in v.items()}] for n,v in q['tab']],'X is not rebuilt'
                E,e=solve('Q',M,p,T,st,kv,m,0);t=json.loads(json.dumps(S.table(E,'Q')));y=walk(t,p,p+T,M,every=False);assert max(y)<=e<128*(max(y)//128+1);done[p]=(t,e-p)
                R.append((e0-p,e-p,*[med(Z,p,lambda k_,i,w:k_=='k' and w==3) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='k' and w==2) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='s' and i in V and w==3) for Z in(E0,E)]))
            q['tab']=done[p][0];q['arm']+='W';q['by']='X, 162 heads at 2 bit from the first new token';assert r['rid'].count(f'{c}60X')==1;r['rid']=r['rid'].replace(f'{c}60X',f'{c}60XW')
        s=json.dumps(d);F=SP+f'q179{c}60XW{z}.json';assert not os.path.exists(F) or open(F).read()==s;open(F,'w').write(s)
    print(k,'X | XW medians in new tokens: held %d %d, KV to 3 %d %d, KV to 2 %d %d, dear slow heads to 3 %d %d'%tuple(np.median(np.array(R),0)),flush=True)
