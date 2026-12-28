"""mk248.py (host) CELL..: step 248, the first rule with NO head chosen by labels or half life (c175 of all models, premise corrected): arm XC = arm X, but every state head that X's own queue has at 2 bit in the lowest end state planned (N16 .50, median prompt: 573 heads) goes to 2 bit at the FIRST new token, the same set at every cap; the rest by X's queue. This is the THINKING half (answers of it are told too); the answer half (mk248b.py) starts from </think>: widths of the state solved again by X's price for the bytes left at t + L
FROZEN before any output, N8 .60 first: the whole rule (XC thinking + solved-again answer, all 400 texts, main table's grader) is KEPT if total >= 85.0 and puzzles >= 84 (kill numbers of Gemini, Opus, Fable in c175: 85), DEAD if total < 80.0 (no better than XW); between: OPEN, compared with XR by paired interval. Early look allowed on the thinking half, no accuracy: share of maths texts that close, against XW 97.8 %, X 42.9 %: below 80 % the rule is dead and the answer half is not run
Forecast (lead): maths close 95 %, whole rule 86 (90 | 83)"""
import json,os,sys,inspect,numpy as np,sched179 as S
from verify179 import walk,grid
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=[]
t=inspect.getsource(S.solve);a='for i in range(768): upd(i)\n';b='S=float(UB);E=[]\n';assert t.count(a)==1 and t.count(b)==1
t=t.replace(a,'for i in W0: q[i]=len(H[i])\n    '+a).replace(b,"S=float(UB)-len(W0)*(B[4]-B[0]);E=[(p,'s',i,2) for i in W0]\n");g=dict(vars(S));g['W0']=W0;exec(t,g);solve=g['solve']
HERE=os.path.dirname(os.path.abspath(__file__));x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);assert S.B[4]-S.B[0]==19008-7488
med=lambda E,p,c:int(np.median([n-p for n,k,i,w in E if c(k,i,w)] or [-1]));f=np.load(A+'E-0194/feat217.npz');o=np.argsort(f['half'],kind='stable');slow=np.zeros(768,bool);slow[o[384:]]=1;V=set(np.where(slow&(f['x']==3))[0].tolist())
r0=sorted(json.load(open(SP+'q179c50X0.json'))['rows'],key=lambda y:len(y['prompt_ids']))[100];p0=len(r0['prompt_ids']);e_,_=S.solve('Q',r0['meta']['M'],p0,24576,st,kv,m,0);w_=np.full(768,8)
for n_,k_,i_,b_ in e_:
    if k_=='s': w_[i_]=b_
W0+=np.where(w_==2)[0].tolist();np.save(A+'E-0194/set248.npy',np.array(W0));print(len(W0),'heads at 2 bit from the first new token')
for c in sys.argv[1:]:
    k={'a':'N4','b':'N8','c':'N16'}[c[0]];T=S.LIM[k];R=[]
    for z in '01':
        d=json.load(open(SP+f'q179{c}X{z}.json'));done={}
        for r in d['rows']:
            p=len(r['prompt_ids']);M=r['meta']['M'];q=r['meta']
            if p not in done:
                E0,e0=S.solve('Q',M,p,T,st,kv,m,0);assert S.table(E0,'Q')==[[n,{k_:[list(v_) for v_ in w_] for k_,w_ in v.items()}] for n,v in q['tab']],'X is not rebuilt'
                E,e=solve('Q',M,p,T,st,kv,m,0);t=json.loads(json.dumps(S.table(E,'Q')));y=walk(t,p,p+T,M,every=False);assert max(y)<=e<128*(max(y)//128+1);done[p]=(t,e-p)
                R.append((e0-p,e-p,*[med(Z,p,lambda k_,i,w:k_=='k' and w==3) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='k' and w==2) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='s' and i in V and w==3) for Z in(E0,E)]))
            q['tab']=done[p][0];q['arm']+='C';q['by']='X, 573 heads (its N16 .50 end state) at 2 bit from the first new token';assert r['rid'].count(f'{c}X')==1;r['rid']=r['rid'].replace(f'{c}X',f'{c}XC')
        s=json.dumps(d);F=SP+f'q179{c}XC{z}.json';assert not os.path.exists(F) or open(F).read()==s;open(F,'w').write(s)
    print(k,'X | XC medians in new tokens: held %d %d, KV to 3 %d %d, KV to 2 %d %d, dear slow heads to 3 %d %d'%tuple(np.median(np.array(R),0)),flush=True)
