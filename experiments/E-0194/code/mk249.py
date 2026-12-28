"""mk249.py (host) CELL..: step 249 (p121), arm XE = arm XC of step 248 with ONE change: the same 573 heads go to 2 bit not at the first token but all together at the FIRST token at which memory is full; before it nothing is lowered, after it X's queue. The moment follows from the cap, no hand time. Reason: step 220 (fork at 6,144 tokens, cap off): the 162 heads cut late still end maths (71.5 against 27.0) and harm puzzles little (-8.5); at N16 .50 45 of 200 puzzles never close with the cut at token 0
FROZEN before any output. Thinking half, N16 .50, share of texts that close: GO ON to the answer half if puzzles >= 87 % (X 91, XW 77.5) and maths >= 80 % (X 44.5 ended, XW 98); puzzles < 82 %: waiting does not save them; maths < 65 %: the cut must come early, so one moment cannot serve both. N8 .50 told beside it (the choice by prompt there 88.2)
Forecast (lead): N16 puzzles 89 %, maths 84 %; N8 .50 puzzles 90 %, maths 88 %"""
import json,os,sys,inspect,numpy as np,sched179 as S
from verify179 import walk,grid
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=[]
t=inspect.getsource(S.solve);a='for i in range(768): upd(i)\n';b='S=float(UB);E=[]\n';assert t.count(a)==1 and t.count(b)==1
w='        while S+WIN+b*(B4-(SV*cut).sum())>M:\n';assert t.count(w)==1
t=t.replace(b,"S=float(UB);E=[];fst=1\n").replace(w,"        if fst and S+WIN+b*(B4-(SV*cut).sum())>M:\n            fst=0;S-=len(W0)*(B[4]-B[0]);E+=[(n,'s',i,2) for i in W0]\n            for i in W0: q[i]=len(H[i]);r[i]=np.inf\n"+w);g=dict(vars(S));g['W0']=W0;exec(t,g);solve=g['solve']
HERE=os.path.dirname(os.path.abspath(__file__));x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);assert S.B[4]-S.B[0]==19008-7488
med=lambda E,p,c:int(np.median([n-p for n,k,i,w in E if c(k,i,w)] or [-1]));f=np.load(A+'E-0194/feat217.npz');o=np.argsort(f['half'],kind='stable');slow=np.zeros(768,bool);slow[o[384:]]=1;V=set(np.where(slow&(f['x']==3))[0].tolist())
r0=sorted(json.load(open(SP+'q179c50X0.json'))['rows'],key=lambda y:len(y['prompt_ids']))[100];p0=len(r0['prompt_ids']);e_,_=S.solve('Q',r0['meta']['M'],p0,24576,st,kv,m,0);w_=np.full(768,8)
for n_,k_,i_,b_ in e_:
    if k_=='s': w_[i_]=b_
W0+=np.where(w_==2)[0].tolist();assert np.load(A+'E-0194/set248.npy').tolist()==W0;print(len(W0),'heads to 2 bit when memory is first full')
for c in sys.argv[1:]:
    k={'a':'N4','b':'N8','c':'N16'}[c[0]];T=S.LIM[k];R=[];FF=[]
    for z in '01':
        d=json.load(open(SP+f'q179{c}X{z}.json'));done={}
        for r in d['rows']:
            p=len(r['prompt_ids']);M=r['meta']['M'];q=r['meta']
            if p not in done:
                E0,e0=S.solve('Q',M,p,T,st,kv,m,0);assert S.table(E0,'Q')==[[n,{k_:[list(v_) for v_ in w_] for k_,w_ in v.items()}] for n,v in q['tab']],'X is not rebuilt'
                E,e=solve('Q',M,p,T,st,kv,m,0);t=json.loads(json.dumps(S.table(E,'Q')));y=walk(t,p,p+T,M,every=False);assert max(y)<=e<128*(max(y)//128+1);done[p]=(t,e-p)
                FF.append(E[0][0]-p);R.append((e0-p,e-p,*[med(Z,p,lambda k_,i,w:k_=='k' and w==3) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='k' and w==2) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='s' and i in V and w==3) for Z in(E0,E)]))
            q['tab']=done[p][0];q['arm']+='E';q['by']='X, 573 heads (its N16 .50 end state) to 2 bit when memory is first full';assert r['rid'].count(f'{c}X')==1;r['rid']=r['rid'].replace(f'{c}X',f'{c}XE')
        s=json.dumps(d);F=SP+f'q179{c}XE{z}.json';assert not os.path.exists(F) or open(F).read()==s;open(F,'w').write(s)
    print('first full at new token, 5 / 50 / 95 %',np.percentile(FF,[5,50,95]).round())
    print(k,'X | XE medians in new tokens: held %d %d, KV to 3 %d %d, KV to 2 %d %d, dear slow heads to 3 %d %d'%tuple(np.median(np.array(R),0)),flush=True)
