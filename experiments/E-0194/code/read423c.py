"""read423.py [smoke] (step 423, rounds i43, i44, c182, c183; FROZEN 2027-01-02 02:3x before any log p existed). Does a label-free distance measured on a plan's OWN text order plans as their answers do?
d_t = log q(x_t) - log p(x_t): q the compressed run itself (stored by the engine), p = W4 alone (score423.py), both full softmax at temperature 1; clipped at +-20 nats.
 D  mean of d_t. E = binary KL of </think> (q_end against p_end; p_end below the top 20 is set to min(the 20th, q_end), so E is a lower bound there; REPAIRED 02:43 after the smoke, before any pair was read: with the 5th as p_end the uncoded run got E .29 and Dc -.24 m nats where both must be 0). Dc = mean over tokens other than </think> of [log q - log(1-q_end)] - [log p - log(1-p_end)].
WINDOW, a pair and a prompt: from the earlier FIRST CUT of the two arms (schedule, not outcome) to the text's end or the length limit both arms share (the shorter arm's memory limit); a text enters if open there in BOTH arms, same item and seed; share left out is printed. Beside: (a) the first 2,048 tokens of it, (c) all tokens.
STATISTIC: mean over a text's window, seeds averaged, difference A - B, items resampled inside task and length 10,000 times, 95 %. Lower = nearer W4 alone. Lengths pooled with equal weight.
BAR PAIRS (A - B in answers, shown): main Of - Og 8K -7.25; Og - Oh +4.5, Og - Oy +3.81 (8K + 16K); Og - H 8K (+7.2 inside H's limit); Og - A 8K +19.5. Counters Oa - On +2.68; Og - H +3.55; Ot (KV kept at 4 bit) - Og6 +2.01 (60 slots both; p207, before any pair was read).
 RIGHT = sign of D opposite to the sign of the answers, interval off 0. WRONG = the other sign, interval off 0. Of - Og counts WRONG at its point estimate.
 MAIN VERDICT on D over the five main pairs; CONTENT VERDICT on Dc over the three counter pairs: PASS all RIGHT; FAIL any WRONG; else OPEN. Both must pass before a queue is priced by it. D passes and Dc does not = it sees endings: not credited to allocation.
BESIDE, no verdict: Og - Op (answers 8K + 16K +3.75, +2.2 [-1.0, 5.4] with new draws, 4K -4.2), Og - Ol, Og - Ot at 4K and 8K (level), V - X 16K, T - X 4K (older engine, coded prompt: provisional), nothing lowered (kwZ1) - Og on the counters, and the engine check kwEX (nothing coded): |D| is the floor of the method.
FORECASTS: Codex and Claude both: Of - Og WRONG, Og - Op wrong, the others right; Claude: FAIL 65 %. Lead: the same, FAIL 75 %."""
import json,sys,os,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=B+'E-0191/specs/q179';OUT=B+'E-0194/s423/out'+('_smoke/' if 'smoke' in sys.argv else '/');g=np.random.default_rng(423);MEM={}
def arm(n):
    if n in MEM: return MEM[n]
    z=np.load(OUT+n+'.npz');m=z['p']+z['n'];c=np.r_[0,np.cumsum(m)];S={x['rid']:x for x in json.load(open(SP+n+'.json'))['rows']};o={}
    for j,l in enumerate(open(f'{B}E-0194/b/q179{n}.jsonl')):
        d=json.loads(l);assert d['rid']==z['rid'][j];p=int(z['p'][j]);lp=z['lp'][c[j]+p+1:c[j+1]].astype(float)
        if not lp.any(): continue
        le=z['le'][c[j]+p+1:c[j+1]];lk=z['lk'][c[j]+p+1:c[j+1]].astype(float);st=np.array(d['st']);x=S[d['rid']];me=x['meta']
        if 'pmk' in me:
            nb=me['pmk']['nb'];n4=next(k for k in range(1,400) if k*17408>nb*9216);cut=128*n4;lim=min(p+x['n_end'],128*nb+127)
        else: cut=me['tab'][0][0] if me.get('tab') else 10**9;lim=p+x['n_end']
        o[me['item'],int(me['idx']) if me['task']=='cnt' else d['seed']]=dict(p=p,cut=cut,lim=lim,tok=np.array(d['gen'][1:]),lq=st[:,0],qe=np.minimum(st[:,1],-1e-6),lp=lp,pe=np.minimum(np.where(np.isnan(le),np.minimum(lk,st[:,1]),le).astype(float),-1e-6),task=me['task'],item=me['item'])
    MEM[n]=o;return o
TE=248069
def parts(t,a,b):
    i,j=max(a-t['p']-1,0),min(b-t['p']-1,len(t['lq']))
    if j<=i: return None
    lq,lp,qe,pe,k=(t[x][i:j] for x in('lq','lp','qe','pe','tok'));f=lambda v:np.log1p(-np.exp(v));r=k!=TE
    return np.array([np.clip(lq-lp,-20,20).mean(),np.clip((lq-f(qe))-(lp-f(pe)),-20,20)[r].mean() if r.any() else np.nan,(np.exp(qe)*(qe-pe)+(1-np.exp(qe))*(f(qe)-f(pe))).mean()])
def pair(cells,A,Bn,seeds=(0,1)):
    res={}
    for w in('main','a','c'):
        U=[];left=tot=0
        for c in cells:
            G={}
            for s in seeds:
                x,y=(arm(f'{c}{n}{"" if s is None else s}') for n in(A,Bn))
                for k in sorted(set(x)&set(y)):
                    u,v=x[k],y[k];assert u['p']==v['p'];t0=min(u['cut'],v['cut']) if w!='c' else 0;t1=min(u['lim'],v['lim']) if w!='c' else 10**9
                    if w=='a': t1=min(t1,t0+2048)
                    P,Q=parts(u,t0,t1),parts(v,t0,t1);tot+=1
                    if P is None or Q is None: left+=1;continue
                    G.setdefault((u['task'],u['item']),[]).append(np.r_[P-Q,Q])
            U.append({t:np.array([np.nanmean(v,0) for k,v in G.items() if k[0]==t]) for t in {k[0] for k in G}})
        def stat(r):
            o=[]
            for G in U:
                n=sum(map(len,G.values()));o.append(sum((v[g.integers(len(v),size=len(v))] if r else v).sum(0) for v in G.values())/n)
            return np.mean(o,0)
        e=stat(0);b=np.array([stat(1) for _ in range(10000)]);lo,hi=np.percentile(b,(2.5,97.5),0);res[w]=(e,lo,hi,left,tot)
    return res
def show(name,cells,A,Bn,ans,seeds=(0,1)):
    r=pair(cells,A,Bn,seeds);o={}
    for w,(e,lo,hi,left,tot) in r.items():
        print(f'{name:22s} {w:4s} '+' | '.join(f'{q} {1e3*e[i]:+.2f} [{1e3*lo[i]:+.2f}, {1e3*hi[i]:+.2f}] of {1e3*e[3+i]:.1f}' for i,q in enumerate(('D','Dc','E')))+f' m nats a token | left out {left} of {tot}')
        if w=='main' and ans:
            for i,q in enumerate(('D','Dc','E')): o[q]='OPEN' if lo[i]<=0<=hi[i] else('RIGHT' if (e[i]<0)==(ans>0) else 'WRONG')
            if A=='Of' and (e[0]>0)==(ans>0): o['D']='WRONG'
            print(f'{"":22s} answers {ans:+.2f}: '+', '.join(f'{k} {v}' for k,v in o.items()),flush=True)
    return o
if __name__=='__main__':
    e=arm('kwEX');q=np.array([parts(t,0,10**9) for t in e.values()]);print('ENGINE, nothing coded: D %.2f, Dc %.2f, E %.3f m nats a token, text s.d. %.2f'%(*(1e3*q.mean(0)),1e3*q[:,0].std()))
    if 'smoke' in sys.argv:
        for a in('u50Og0','kr1Og'): q=np.array([parts(t,0,10**9) for t in arm(a).values()]);print(a,len(q),1e3*q.mean(0))
        sys.exit()
    uv=('u50','v50');k=('kr1',);N=(None,)
    M=[show('Of - Og 8K',('u50',),'Of','Og',-7.25),show('Og - Oh 8K+16K',uv,'Og','Oh',4.5),show('Og - Oy 8K+16K',uv,'Og','Oy',3.81),show('Og - H 8K',('u50',),'Og','H',7.2),show('Og - A 8K',('u50',),'Og','A',19.5)]
    C=[show('cnt Oa - On',k,'Oa','On',2.68,N),show('cnt Og - H',k,'Og','H',3.55,N),show('cnt Ot - Og6',k,'Ot','Og6',2.01,N)]
    V=lambda v:'FAIL' if 'WRONG' in v else('PASS' if set(v)=={'RIGHT'} else 'OPEN')
    print('MAIN VERDICT (D):',V([x['D'] for x in M]),'| CONTENT VERDICT (Dc):',V([x['Dc'] for x in C]))
    print('--- beside')
    for a in(('Og - Op 8K+16K',uv,'Og','Op',3.75),('Og - Op 4K',('r50',),'Og','Op',-4.2),('Og - Ol 4K',('r50',),'Og','Ol',0),('Og - Ol 8K',('u50',),'Og','Ol',0),('Og - Ot 4K',('r50',),'Og','Ot',0),('Og - Ot 8K',('u50',),'Og','Ot',0),('V - X 16K (old)',('c50',),'V','X',-8.2),('T - X 4K (old)',('a50',),'T','X',-7.0)): show(*a)
    # nothing lowered against the method on the counters: names of two families, so joined by hand
    MEM['kr1Zz']=arm('kwZ1');show('cnt nothing low - Og6',k,'Zz','Og6',1.02,N)
