"""mk224.py (host): step 224, round 5 (c166, all five models): arm XW = arm X (every price, width, constant, cap, item, seed the same) but the 162 slow heads whose cut to 2 bit had a POSITIVE measured value on calibration items (step 223: maths +52.0, puzzles +3.5) go to 2 bit at the FIRST new token, before memory is full; all other steps by X's own queue, with the 1.87 MB this frees. Specs q179{a,b,c}50XW{0,1} from q179{..}50X{0,1}
FROZEN before any output: PRIMARY N8 .50. PAYS if XW - X >= +3 with lower end > 0 and puzzles >= -5; KILLED if XW - X < +2 or puzzles < -8; else OPEN. N4, N16 told beside (N4: no calibration item is that short). A gain is a gain of TIMING of these heads, not yet of a method: the set was found by a group fork, the head-by-head score is owed.
Forecast (lead): N8 maths +10, puzzles 0, all +5; N4 +2; N16 +4. (Codex +12 / +2; Opus +14 / -4; Fable +10 / -2; Gemini +18 to +26 / +2 to +6)"""
import json,os,inspect,numpy as np,sched179 as S
from verify179 import walk,grid
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=[int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']];assert len(set(W0))==162
t=inspect.getsource(S.solve);a='for i in range(768): upd(i)\n';b='S=float(UB);E=[]\n';assert t.count(a)==1 and t.count(b)==1
t=t.replace(a,'for i in W0: q[i]=len(H[i])\n    '+a).replace(b,"S=float(UB)-len(W0)*(B[4]-B[0]);E=[(p,'s',i,2) for i in W0]\n");g=dict(vars(S));g['W0']=W0;exec(t,g);solve=g['solve']
HERE=os.path.dirname(os.path.abspath(__file__));x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);assert S.B[4]-S.B[0]==19008-7488
med=lambda E,p,c:int(np.median([n-p for n,k,i,w in E if c(k,i,w)] or [-1]));f=np.load(A+'E-0194/feat217.npz');o=np.argsort(f['half'],kind='stable');slow=np.zeros(768,bool);slow[o[384:]]=1;V=set(np.where(slow&(f['x']==3))[0].tolist())
for k,c in S.CL.items():
    T=S.LIM[k];R=[]
    for z in '01':
        d=json.load(open(SP+f'q179{c}50X{z}.json'));done={}
        for r in d['rows']:
            p=len(r['prompt_ids']);M=r['meta']['M'];q=r['meta']
            if p not in done:
                E0,e0=S.solve('Q',M,p,T,st,kv,m,0);assert S.table(E0,'Q')==[[n,{k_:[list(v_) for v_ in w_] for k_,w_ in v.items()}] for n,v in q['tab']],'X is not rebuilt'
                E,e=solve('Q',M,p,T,st,kv,m,0);t=json.loads(json.dumps(S.table(E,'Q')));y=walk(t,p,p+T,M,every=False);assert max(y)<=e<128*(max(y)//128+1);done[p]=(t,e-p)
                R.append((e0-p,e-p,*[med(Z,p,lambda k_,i,w:k_=='k' and w==3) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='k' and w==2) for Z in(E0,E)],*[med(Z,p,lambda k_,i,w:k_=='s' and i in V and w==3) for Z in(E0,E)]))
            q['tab']=done[p][0];q['arm']+='W';q['by']='X, 162 heads at 2 bit from the first new token';assert r['rid'].count(f'{c}50X')==1;r['rid']=r['rid'].replace(f'{c}50X',f'{c}50XW')
        s=json.dumps(d);F=SP+f'q179{c}50XW{z}.json';assert not os.path.exists(F) or open(F).read()==s;open(F,'w').write(s)
    print(k,'X | XW medians in new tokens: held %d %d, KV to 3 %d %d, KV to 2 %d %d, dear slow heads to 3 %d %d'%tuple(np.median(np.array(R),0)),flush=True)
