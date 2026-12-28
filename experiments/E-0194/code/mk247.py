"""mk247.py (host): step 247, the simple rival of the rise (c174, all models): the SAME 162 slow heads as arm XW, FIXED at 3 or 4 bit from the first new token instead of 2 (arm XF3, XF4); X's queue does everything else and never picks them; only when nothing else can go lower do they follow (4 > 3 > 2, all together), so no arm ends earlier than all-2-bit allows. Same prices, constants, cap, items, seeds as X and XW. Specs q179{cell}XF{3,4}{0,1} from q179{cell}X{0,1}
FROZEN before any output, on all 400 texts of a cell, main table's grader with the end rule, items bootstrap: the rise (step 246, XR) keeps its claim only if XR - XF >= +2 against the BETTER of XF3, XF4 (picked with right answers: generous to the rival); if a fixed width is within 2 points or ahead, a width that rises is not needed and the fixed one is reported
Forecast (lead), N8 .60: XF3 maths 75, puzzles 75 (total 75); XF4 maths 50, puzzles 85 (total 68); XR 87"""
import json,os,sys,inspect,numpy as np,sched179 as S
from verify179 import walk
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=sorted(int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']);assert len(set(W0))==162
def make(w):
    t=inspect.getsource(S.solve);k=S.W.index(w)
    for a,b in(('for i in range(768): upd(i)\n','for i in W0: q[i]=len(H[i])\n    for i in range(768): upd(i)\n    low=[v for v in(3,2) if v<w0]\n'),
               ('S=float(UB);E=[]\n',"S=float(UB)-len(W0)*(B[4]-B[W.index(w0)]);cw=w0;E=[(p,'s',i,w0) for i in W0]\n"),
               ('            if x[j]==np.inf and (y[i]==np.inf or not free): return',"            if x[j]==np.inf and y[i]==np.inf and low: v=low.pop(0);E+=[(n,'s',i_,v) for i_ in W0];S-=len(W0)*(B[W.index(cw)]-B[W.index(v)]);cw=v;continue\n            if x[j]==np.inf and (y[i]==np.inf or not free): return")):
        assert t.count(a)==1,a;t=t.replace(a,b)
    g=dict(vars(S));g.update(W0=W0,w0=w);exec(t,g);return g['solve']
HERE=os.path.dirname(os.path.abspath(__file__));x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);assert m[W0][:,[S.W.index(w) for w in(2,3,4)]].all()
for c in sys.argv[1].split(','):
    T=S.LIM[{'a':'N4','b':'N8','c':'N16'}[c[0]]]
    for w in(3,4):
        solve=make(w);R=[]
        for z in '01':
            d=json.load(open(SP+f'q179{c}X{z}.json'));dw=json.load(open(SP+f'q179{c}XW{z}.json'));done={}
            for r,rw in zip(d['rows'],dw['rows']):
                p=len(r['prompt_ids']);q=r['meta'];M=q['M'];assert r['prompt_ids']==rw['prompt_ids'] and r['seed']==rw['seed']
                if p not in done:
                    E0,e0=S.solve('Q',M,p,T,st,kv,m,0);assert S.table(E0,'Q')==[[n,{k_:[list(v_) for v_ in w_] for k_,w_ in v.items()}] for n,v in q['tab']],'X is not rebuilt'
                    E,e=solve('Q',M,p,T,st,kv,m,0);t=json.loads(json.dumps(S.table(E,'Q')));y=walk(t,p,p+T,M,every=False);assert max(y)<=e<128*(max(y)//128+1);yw=walk(rw['meta']['tab'],p,p+T,M,every=False)
                    f=[n-p for n,k,i,v in E if k=='s' and i==W0[0]];done[p]=t;R.append((e-p,max(yw)-p,f[1] if len(f)>1 else -1,f[2] if len(f)>2 else -1))
                q['tab']=done[p];q['arm']+=f'F{w}';q['by']=f'X, 162 heads fixed at {w} bit from the first new token';assert r['rid'].count(f'{c}X')==1;r['rid']=r['rid'].replace(f'{c}X',f'{c}XF{w}')
            s=json.dumps(d);P=SP+f'q179{c}XF{w}{z}.json';assert not os.path.exists(P) or open(P).read()==s;open(P,'w').write(s)
        print(c,'XF',w,'medians in new tokens: held',*np.median(np.array(R),0).astype(int)[:2],'(XF | XW); the 162 leave their width (share of prompts, median): ',[(round(float((np.array(R)[:,k]>0).mean()),2),int(np.median([a[k] for a in R if a[k]>0] or [-1]))) for k in(2,3)],flush=True)
