"""rep448.py (Slurm CPU job; step 448, round i63, Codex's cause from OnQ 2610.29378; rules FROZEN 2027-01-02 21:5x before any output): do saved 8K texts fail because they REPEAT themselves, and does the coded state make that more often?
Texts: maths + puzzles, 200 items x 4 draws an arm, as grid437.py. Falling widths .50 (100 slots): W1f = Og Ov, W9f = Of Oi. Nothing lowered (60 slots): E = exact state Ye Yf, W1 = Yw Yx, W9 = Yn Yo, R1 = Yr Ys
MARK   first token at which one identical span of 32 tokens has occurred 3 times without overlap, before the text's end or the item's .50 wall, whichever is first. No key is used
FAIL   not right by the wall. MF = marked and failed, share of all draws
KILL 1 MF of W1f below 24 of 800 (3 points: a perfect rescue earns less)
KILL 2 MF of W1f - MF of E: upper 95 % < 3 points (the exact state repeats and fails as often: the state's code is not the cause)
else   Codex's test 2: exact state from the marked prefixes on
BESIDE share marked among right texts (a mark that right texts carry too is no sign of failure); W9f - W1f; LOOP = at the stop, at least half of the last 1,024 tokens lie in a 32-token span seen twice or more before
Forecast (lead): right texts carry the mark often (tables of a puzzle written again), KILL 2 at 65 %"""
import json,os,re,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';W={int(k):v+128 for k,v in json.load(open(H+'/wall407_u50.json')).items()};K=32
def one(g,stop):
    g=np.asarray(g[:stop],np.int32).tobytes();n=len(g)//4;c={};mark=-1;rep=np.zeros(n+1,bool)
    for i in range(n-K+1):
        h=hash(g[4*i:4*(i+K)]);x=c.get(h)
        if x is None: c[h]=[i,1]
        elif i>=x[0]+K:
            x[0]=i;x[1]+=1
            if x[1]>=3:
                rep[i:i+K]=True
                if mark<0: mark=i+K
    return mark,float(rep[max(0,n-1024):n].mean()) if n else 0.
def arm(a):
    R=json.load(open(D+f'results/side_q179u50{a}.json'))['rows'];o={}
    for i in(0,1):
        for l in open(D+f'q179u50{a}{i}.jsonl'):
            q=json.loads(l);q.pop('st',None)
            if q['rid'].startswith('c9r'): continue      # the engine's own control text, one in each file
            k=[x for x in(q['rid'],f"{q['meta']['item']}#{i+1}",f"{q['group']}#{i+1}") if x in R];assert k and k[0][-2:]==f'#{i+1}',(q['rid'],k);r=R[k[0]];assert len(q['gen'])==r['n'] and len(q['prompt_ids'])==r['p'];w=W[r['p']]
            m,t=one(q['gen'],min(len(q['gen']),w));o[k[0][:-2],i]=(m>=0,t>=.5,r['right'] and r['n']<=w,q['meta']['task']=='zebra',m)
    assert len(o)==400,(a,len(o));print(a,'read',flush=True);return o
if __name__=='__main__':
    assert one(list(range(100))+list(range(40))*2,180)[0]>0 and one(list(range(500)),500)[0]<0 and one(list(range(40))*2,80)[0]<0
    F={'W1f':('Og','Ov'),'W9f':('Of','Oi'),'E':('Ye','Yf'),'W1':('Yw','Yx'),'W9':('Yn','Yo'),'R1':('Yr','Ys')};X={};ids=None
    for k,v in F.items():
        P=[arm(a) for a in v];J=sorted({i for i,_ in P[0]});ids=ids or J;assert J==ids and len(J)==200;X[k]=np.array([[p[j,s] for p in P for s in(0,1)] for j in J],float)
    np.savez(H+'/../rep448.npz',ids=ids,**X);n=200;M=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);ci=lambda d:'%+.2f [%.2f, %.2f]'%(100*d.mean(),*np.percentile(100*(M@d)/n,(2.5,97.5)));MF={}
    for k,x in X.items():
        m,t,r,z,p=[x[...,i] for i in range(5)];m,t,r=m>0,t>0,r>0;MF[k]=(m&~r).mean(1);print(f'{k:4s} right {100*r.mean():.1f} | marked {100*m.mean():.1f} | of right texts {100*(m&r).sum()/r.sum():.1f} %, of failed {100*(m&~r).sum()/(~r).sum():.1f} % | MF {ci(MF[k])} ({int((m&~r).sum())} of 800; maths {100*(m&~r)[z[:,0]==0].mean():.1f}, puzzles {100*(m&~r)[z[:,0]==1].mean():.1f}) | LOOP at the stop and failed {ci((t&~r).mean(1))}, and right {100*(t&r).mean():.2f} | mark at token, median {np.median(p[m]) if m.any() else -1:.0f}')
    for a,b in(('W1f','E'),('W9f','W1f'),('W1','E'),('W9','E'),('R1','E')): print(f'MF {a} - {b}',ci(MF[a]-MF[b]))
    d=MF['W1f']-MF['E'];hi=np.percentile(100*(M@d)/n,97.5);print('VERDICT','KILL 1' if MF['W1f'].sum()*4<24 else 'KILL 2' if hi<3 else 'GO to the exact-state replay',flush=True)
