"""mk261.py CELL (host): step 261, WHICH PART OF XF3 (162 long-memory heads at 3 bit from the first new token, N8 .50 72.5 against X 58.2) MAKES THE GAIN: that they are lowered EARLY, or that they are never written at 2 BIT? Arm XN = arm X, cuts only when memory is full, in X's order by X's prices, but the 162 heads (long own half life, X's price would end them at 2 bit; found without labels) may not go to 2 bit until nothing else can be lowered; then all together, so no arm ends earlier than all-2-bit allows
WHY (step 256): what a 2-bit stretch leaves stays in the state of these heads; a 2-bit write loses about 4.7 % of old content (half life 14 writes), a 3-bit write .14 % (about 500), their own half life is 32 to 784
FROZEN before any output, N8 .50, 400 texts, main grader, items bootstrap: share = (XN - X) / (XF3 - X). FLOOR carries it if XN - X lower end > 0 and share >= .6; EARLY CUT carries it if XN - X < +4; else both. By task told beside (puzzles +12.4, maths +16.5 are XF3's)
Forecast (lead): XN 63: puzzles 83 (floor), maths 41 (nothing: maths gains by early low bits)"""
import json,os,sys,inspect,numpy as np,sched179 as S
from verify179 import walk
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=sorted(int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']);t=inspect.getsource(S.solve)
for a,b in (('S=float(UB);E=[]\n','S=float(UB);E=[];open_=[1]\n'),("            if x[j]==np.inf and (y[i]==np.inf or not free): return","            if x[j]==np.inf and y[i]==np.inf and open_:\n                open_.pop()\n                for h in W0: c=H[h][q[h]-1][1] if q[h] else 4; E.append((n,'s',h,2)); S-=B[c]-B[0]\n                continue\n            if x[j]==np.inf and (y[i]==np.inf or not free): return")): assert t.count(a)==1,a;t=t.replace(a,b)
g=dict(vars(S));g['W0']=W0;exec(t,g);HERE=os.path.dirname(os.path.abspath(__file__));x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);m2=m.copy();m2[W0,0]=False
c=sys.argv[1];T=S.LIM[{'a':'N4','b':'N8','c':'N16'}[c[0]]];R=[]
for z in '01':
    d=json.load(open(SP+f'q179{c}X{z}.json'));done={}
    for r in d['rows']:
        p=len(r['prompt_ids']);q=r['meta'];M=q['M']
        if p not in done:
            E0,e0=S.solve('Q',M,p,T,st,kv,m,0);assert S.table(E0,'Q')==[[n,{k_:[list(v_) for v_ in w_] for k_,w_ in v.items()}] for n,v in q['tab']],'X is not rebuilt'
            E,e=g['solve']('Q',M,p,T,st,kv,m2,0);t_=json.loads(json.dumps(S.table(E,'Q')));y=walk(t_,p,p+T,M,every=False);assert max(y)<=e<128*(max(y)//128+1);done[p]=t_;s=set(W0);R.append((e0-p,e-p,min(n-p for n,k,i,w in E if k=='s' and i in s and w==2) if any(k=='s' and i in s and w==2 for n,k,i,w in E) else -1,min([n-p for n,k,i,w in E0 if k=='s' and i in s and w==2] or [-1])))
        q['tab']=done[p];q['arm']+='N';q['by']='X, 162 heads not below 3 bit before all else is lowest';assert r['rid'].count(f'{c}X')==1;r['rid']=r['rid'].replace(f'{c}X',f'{c}XN')
    P=SP+f'q179{c}XN{z}.json';assert not os.path.exists(P);json.dump(d,open(P,'w'))
print(c,'new tokens held X, XN; first 2-bit write of the 162 in XN, in X (medians)',np.median(np.array(R),0).astype(int))
