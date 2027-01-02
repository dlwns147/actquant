"""grid437.py (Slurm CPU job; step 437; rules FROZEN 2027-01-02 16:2x before any output; round i56, Codex's hypothesis): does once in 9 (W9) make the model check finished work again, more than every write (W1)?
Saved 8K puzzles only, no new text. Falling widths .50: W9 = Of Oi, W1 = Og Ov (100 slots). Nothing lowered: E = Ye Yf, W1 = Yw Yx, W9 = Yn Yo, R1 = Yr Ys (60 slots). Four draws an item; never paired across the two slot counts
GRID   first line of the thinking after which the running grid (last statement a cell, regex of E-0187 textfail187.py) has ALL cells and none false; 80 % of cells beside. The key is used as a diagnostic only: the puzzle has one solution, so 'true' = 'consistent with all clues'. No score may use it
RATE   statements of a cell already stated truly, per 1,000 tokens, from GRID to the end of the thinking or the item's .50 wall, whichever is first; pooled over texts (sum / sum), items resampled 20,000 times
FAIL   not right by the wall; split: GRID before the wall / no GRID before it
VALID  at least 60 % of texts right by the wall have a GRID in every arm, else 80 % is the main reading, else VOID
KILL   falling W9 - W1: upper 95 % of RATE <= 0, or upper 95 % of FAIL-with-GRID <= 0 -> DEAD
PASS   both lower 95 % > 0 (falling) -> next: the code exchanged after a finished operation, from one prefix (decided then)
STOP   RATE holds 0 while FAIL-with-GRID is above 0: a direct change in when texts stop: dropped (the user does not credit that)
else   OPEN -> the saved .60 comparison once, then parked
CEILING for the METHOD (W1, falling): share of all texts with FAIL-with-GRID = most a repair of this kind returns on puzzles; x 1/2 (maths + puzzles), x 1/3 (three tasks). Upper 95 % of x 1/2 below 3 -> no repair is built, whatever RATE says. Beside it the same share less that of the exact state (nothing lowered): what restoring the exact model's behaviour could return"""
import json,os,re,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,os.path.join(H,'../../E-0187/code')]
from textfail187 import HYP,norm
import mkfa320
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';T=mkfa320.tok();W={int(k):v+128 for k,v in json.load(open(H+'/wall407_u50.json')).items()};CELL=re.compile(r'\b(?:house|h)\s*#?(\d)\b',re.I);SIDE=re.compile(r'\b(left|right|next|between|neighbor)',re.I)
def one(gen,gold,wall):
    c=[0];P=[]
    for i in range(0,len(gen),64): P.append(T.decode(gen[i:i+64],skip_special_tokens=False));c.append(c[-1]+len(P[-1]))
    t=''.join(P);tk=lambda p:float(np.interp(p,c,[min(64*i,len(gen)) for i in range(len(c))]));hd=gold['header'][1:];G={(int(w[0]),a):norm(v) for w in gold['rows'] for a,v in zip(hd,w[1:])};val={}
    for (h,a),v in G.items(): val.setdefault(v,a)
    vals=sorted(val,key=len,reverse=True);th=t.find('</think>');end=tk(th) if th>=0 else float(len(gen));cur={};seen=set();g=[None,None];rep=[];pos=0
    for line in t.split('\n'):
        p0=pos;pos+=len(line)+1
        if th>=0 and p0>th: break
        for s in re.split(r'(?<=[.;])\s|→|->',line):
            hs=set(CELL.findall(s))
            if len(hs)!=1 or HYP.search(s): continue
            h=int(next(iter(hs)));ns=' '+norm(s)+' ';by={}
            for v in vals:
                if ' '+v+' ' in ns: by.setdefault(val[v],[]).append(v)
            for a,vs in by.items():
                if len(vs)!=1 or (h,a) not in G or SIDE.search(s): continue
                ok=G[h,a]==vs[0]
                if ok:
                    if (h,a) in seen: rep.append(p0)
                    seen.add((h,a))
                cur[h,a]=ok
        for k,q in enumerate((1.,.8)):
            if g[k] is None and len(cur)>=q*len(G) and all(cur.values()): g[k]=pos
    o=[];stop=min(end,wall)
    for x in g:
        q=tk(x) if x is not None else 1e9
        o+=[q,sum(x<=p and tk(p)<=stop for p in rep) if q<stop else 0,max(0.,stop-q) if q<stop else 0.]
    return o
def arm(a):
    R=json.load(open(D+f'results/side_q179u50{a}.json'))['rows'];o={};n=0
    for i in(0,1):
        for l in open(D+f'q179u50{a}{i}.jsonl'):
            q=json.loads(l);del q['st']
            if q['meta']['task']!='zebra': continue
            gold=q['meta']['gold'];gold=json.loads(gold) if isinstance(gold,str) else gold;k=[x for x in(q['rid'],f"{q['meta']['item']}#{i+1}",f"{q['group']}#{i+1}") if x in R];assert k,(q['rid'],q['group'],list(R)[:2]);r=R[k[0]];assert len(q['gen'])==r['n'] and len(q['prompt_ids'])==r['p'],(k,len(q['gen']),r);w=W[r['p']];o[q['group'],i]=one(q['gen'],gold,w)+[float(r['right'] and r['n']<=w)];n+=1
    print(a,'puzzle texts',n,flush=True);return o
if __name__=='__main__':
    X={};F={'W1 falling':('Og','Ov'),'W9 falling':('Of','Oi'),'E':('Ye','Yf'),'W1':('Yw','Yx'),'W9':('Yn','Yo'),'R1':('Yr','Ys')};ids=None
    for k,v in F.items():
        P=[arm(a) for a in v];J=sorted({i for i,_ in P[0]});ids=ids or J;assert J==ids;X[k]=np.array([[p[j,s] for p in P for s in(0,1)] for j in J])
    np.savez(os.environ.get('OUT437',H+'/../grid437.npz'),ids=ids,**{k.replace(' ','_'):v for k,v in X.items()})
    n=len(ids);M=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);ci=lambda d,f=1:'%+.2f [%.2f, %.2f]'%(f*d.mean(),*np.percentile(f*(M@d)/n,(2.5,97.5)));S={}
    for m,o in((1.,0),(.8,3)):
        print(f'== grid at {m:.0%} of cells, {n} puzzles x 4');Z={}
        for k,x in X.items():
            w=x[:,:,6]>0;gw=x[:,:,o+2]>0;f=(~w&gw).mean(1);ng=(~w&~gw).mean(1);Z[k]=(x[:,:,o+1].sum(1),x[:,:,o+2].sum(1),f,ng,100*(gw&w).sum()/w.sum());a,b=Z[k][:2];print(f'{k:11s} right by the wall {100*w.mean():.1f} | of these with a grid {Z[k][4]:.0f} % | grid before the wall {100*gw.mean():.1f} | fail with grid {ci(f,100)} | fail without {ci(ng,100)} | repeats per 1,000 after it {1000*a.sum()/b.sum():.1f} | tokens after it {b.sum()/gw.sum():.0f}')
        for p,q in(('W9 falling','W1 falling'),('W9','W1'),('W1','E'),('W9','E'),('R1','E')):
            a,b=Z[p],Z[q];r=1000*((M@a[0])/(M@a[1])-(M@b[0])/(M@b[1]));r0=1000*(a[0].sum()/a[1].sum()-b[0].sum()/b[1].sum());lo,hi=np.percentile(r,(2.5,97.5));d=a[2]-b[2];print(f'{p} - {q}: RATE {r0:+.2f} [{lo:.2f}, {hi:.2f}] | fail with grid {ci(d,100)} | fail without {ci(a[3]-b[3],100)}');S[m,p,q]=(lo,hi,*np.percentile(100*(M@d)/n,(2.5,97.5)))
        f=Z['W1 falling'][2];print('CEILING of a repair in the method, points: puzzles',ci(f,100),'| x 1/2',ci(f,50),'| x 1/3',ci(f,100/3),'| less the exact state (60 slots)',ci(f-Z['E'][2],100));S[m,'c']=np.percentile(50*(M@f)/n,97.5);S[m,'v']=min(z[4] for z in Z.values())
    m=1. if S[1.,'v']>=60 else .8 if S[.8,'v']>=60 else None
    if m is None: print('VERDICT VOID');sys.exit()
    lo,hi,l2,h2=S[m,'W9 falling','W1 falling'];print('VERDICT at',m,'DEAD' if hi<=0 or h2<=0 else 'PASS' if lo>0 and l2>0 else 'STOP' if l2>0 else 'OPEN','| CEILING','NO REPAIR BUILT' if S[m,'c']<3 else 'room not excluded')
