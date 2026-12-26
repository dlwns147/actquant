"""mk138b.py (host or container): step 138, arms J (LzJ, joint) and P (PMK, PM-KVQ) of joint138.py. Items, order, seeds, parts = bd38S_{00..13} (mk138.py), one cap M = 98,510,688 B.
  go: bd38J_kk, bd38P_kk after walking every prompt length to 16,384 tokens by the formulas below (80 s: srun); then halves a / b of parts 00 01 03 04 05 06 10 11 by mk138h.py, as S and D; prints PM-KVQ's program at this cap and the switch times    smoke: s138J, s138Jb (its KV-only rows on joint123.py), s138Jn (dyn106.py, FP16 state, no switch), s138P
  check SPEC..: OUT.j107.npz against the formulas at every token    same: s138J against the two other drivers    samep: s138P
simJ = mk107.sim (written apart from the drivers' Row) with the signed code's 598,016 B a block; simP = widths from the block count alone"""
import json,os,sys,itertools
import mk107 as K7
A=K7.A;R=K7.R;E=K7.E;PB,WIN,B3,B2,XB=6997856,8388608,851968,598016,25165824;M=98510688;CAP=16384;NEVER=1<<30;HALF=['00','01','03','04','05','06','10','11'];blk=K7.blk;FAR=1<<40;rd=K7.rd;T1=32768;PQ={16:524288,8:270336,4:139264,2:73728}
def simJ(p,end,m,xb=XB): K7.B2,K7.XB=B2,xb;return K7.sim('JB',p,end,m)      # {n: (state FP16, 2-bit blocks, bytes)}
def simO(p,end,m):
    o={}
    for n in range(p+1,end+1): t=blk(n);k=max(0,-((m-PB-WIN-B3*t)//(B3-B2))) if t>blk(p) else 0;b=PB+WIN+B3*t-(B3-B2)*k;o[n]=(False,k,b) if k<=t and b<=m else None
    return o
def simP(p,end,fin,nb):
    """{n: (widths of the 8 layers, bytes)}"""
    o={}
    for n in range(p+1,end+1): t=blk(n);w=[16 if t==blk(p) else next((w for w in(16,8,4,2) if t*PQ[w]<=nb*PQ[f]),0) for f in fin];o[n]=(w,PB+WIN+T1+t*sum(PQ.get(x,1<<50) for x in w)) if all(x>=f for x,f in zip(w,fin)) else None
    return o
def program(m,nb,exact=WIN+T1):
    """PM-KVQ's choice set: numbers of layers that may keep 4 bit at the horizon, whatever the sensitivities"""
    return max((k for k in range(9) if PB+exact+nb*(k*PQ[4]+(8-k)*PQ[2])<=m),default=None)
sim=lambda x,p,e,xb:(lambda m:{'LzJ':lambda:simJ(p,e,m['M'],xb),'LzO':lambda:simO(p,e,m['M']),'PMK':lambda:simP(p,e,m['pmk']['fin'],m['pmk']['nb'])}[m['j']]())(x['meta'])
def check(q,rows,xb=XB):
    o=[];assert int(q['xb'])==xb
    for r,x in enumerate(rows):
        m=x['meta'];p=len(x['prompt_ids']);la=int(q['last'][r]);F=sim(x,p,la,xb);assert la>p and None not in F.values(),(x['rid'],'does not fit')
        for n in range(p+1,la+1):
            f=F[n];assert q['ledger'][r,n]==f[-1]<=m['M'],(x['rid'],n,int(q['ledger'][r,n]),f)
            if m['j']=='PMK': assert q['pw'][r,n].tolist()==f[0] and q['n2'][r,n]==(blk(n) if max(f[0])==2 else 0),(x['rid'],n,q['pw'][r,n].tolist(),f)
            else: assert q['n2'][r,n]==f[1],(x['rid'],n,int(q['n2'][r,n]),f)
        mx=max(v[-1] for v in F.values())
        if m['j']=='PMK': assert int(q['state'][r])==p;s='layers x width from cached tokens '+str([(n,F[n][0]) for n in F if n-1 in F and F[n][0]!=F[n-1][0]])
        else: cv=next((n for n in F if m['j']=='LzJ' and not F[n][0]),-1);assert int(q['state'][r])==(cv if m['j']=='LzJ' else p),(x['rid'],int(q['state'][r]),cv);ag=next((n for n in F if n>cv>0 and F[n][1]>F[cv][1]),-1);s=f'first 2-bit block at {next((n for n in F if F[n][1]),-1)}, state converted at {cv}, lowering again from {ag}'
        o.append(f'{x["rid"]}: prompt {p}, {la-p} tokens, {s}, largest ledger {mx} of {m["M"]}')
    return '\n  '.join(['ledger, widths and switch counts equal the formula at every token']+o)
def out(n,rows,**k): json.dump(dict(dict(plan='HX1017',cmp='HX1017_u2',mode='gen',pb=PB,kv2='signed',cvt='slope'),**k,rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
JS=[[1,['exact']],[NEVER,['rsr']]];rng=lambda v:f'{min(v)} to {max(v)}' if v else 'never'
def go():
    S=[rd(f'bd38S_{k:02d}')['rows'] for k in range(14)];X=[x for s in S for x in s];P=sorted({len(x['prompt_ids']) for x in X});assert len(X)==634==len({x['group'] for x in X}) and all(x['meta']['M']==M and x['n_end']==CAP for x in X);nb=blk(P[-1]+CAP)
    k=program(M,nb);print(f'PM-KVQ at {M} B, horizon {P[-1]+CAP} tokens = {nb} blocks: layers that can keep 4 bit: {k} (if only the last 128 tokens were charged as exact: {program(M,nb,WIN//2+T1)}; with the first 128 tokens exact as in drv3: {program(M,nb,WIN+128*T1)}, None = even 2 bit does not fit); one more 4-bit layer costs {nb*(PQ[4]-PQ[2])} B');assert k==0;fin=[2]*8
    print('rows a part',[len(s) for s in S]);J={p:simJ(p,p+CAP,M) for p in P};Q={p:simP(p,p+CAP,fin,nb) for p in P}
    for a,F in(('J',J),('P',Q)): assert all(None not in f.values() and max(v[-1] for v in f.values())<=M for f in F.values()),a;print(a,'fits at every token of every prompt length, largest ledger',max(v[-1] for f in F.values() for v in f.values()),'of',M)
    print('J, cached tokens: first 2-bit block',rng([n for f in J.values() for n in [next((n for n in f if f[n][1]),0)] if n]),'; state converted',rng([n for f in J.values() for n in [next((n for n in f if not f[n][0]),0)] if n]),'; lowering again',rng([n for f in J.values() for c in [next((n for n in f if not f[n][0]),0)] for n in [next((n for n in f if c and n>c and f[n][1]>f[c][1]),0)] if n]))
    for w in(8,4,2): print('P, cached tokens: all layers to',w,'bit at',rng([next(n for n in f if max(f[n][0])<=w) for f in Q.values() if min(min(v[0]) for v in f.values())<=w]))
    for k,s in enumerate(S):
        out(f'bd38J_{k:02d}',[dict(x,rid=x['group']+'_38J',sched=JS,meta=dict(x['meta'],arm='d38J',j='LzJ')) for x in s]);out(f'bd38P_{k:02d}',[dict(x,rid=x['group']+'_38P',meta=dict(x['meta'],arm='d38P',j='PMK',pmk=dict(fin=fin,nb=nb))) for x in s])
    import subprocess;subprocess.run([sys.executable,os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk138h.py'),'JP',*HALF],check=True)      # same halves as S and D; the whole specs of these parts are not run
def smoke():
    G=min((r for k in range(8) for r in K7.slim(E+f'HC_{k:02d}.jsonl') if 150<len(r['prompt_ids'])<256 and len(r['gen'])>8000),key=lambda r:r['group']);s=next(x for k in range(14) for x in rd(f'bd38S_{k:02d}')['rows'] if x['group']==G['group']);p=len(s['prompt_ids']);assert s['prompt_ids']==G['prompt_ids'];xb=PB+6*B3;print('text',s['group'],'prompt',p)
    g=lambda i,j,m,n,**k:dict(s,rid=f'{i}_{j}',sched=JS if j=='LzJ' else [[1,['rsr']]],n_end=n,meta=dict(s['meta'],arm='s'+j,j=j,M=m,last=p+n,**k));c=xb+WIN+4*B2+100000;d=PB+WIN+blk(p+1500)*B2+100000
    S=[g(0,'LzJ',FAR,1500),g(1,'LzJ',c,1500),g(2,'LzO',FAR,1200),g(3,'LzO',d,1500),g(4,'LzJ',c+2*B2,1500),g(5,'LzJ',c,1500)]
    for x in S: F=sim(x,p,p+x['n_end'],xb);assert None not in F.values(),x['rid']
    F=sim(S[1],p,p+1400,xb);cv=next(n for n in F if not F[n][0]);assert any(F[n][1]>F[cv][1] for n in F if n>cv),'no lowering after the conversion'
    out('s138J',S,smoke=1,xb=xb);out('s138Jb',[dict(S[3 if i==1 else 2],rid=f'b{i}') for i in range(6)]);out('s138Jn',[dict(S[0],rid=f'n{i}',n_end=1200,meta=dict(S[0]['meta'],sw=NEVER,kv=3)) for i in range(6)])
    h=lambda i,fin,nb,n:g(i,'PMK',PB+WIN+T1+nb*sum(PQ[f] for f in fin),n,pmk=dict(fin=fin,nb=nb));S=[h(0,[2]*8,512,1500),h(1,[2]*8,16,1500),h(2,[2]*7+[4],16,1500),h(3,[2]*8,139,1500),h(4,[2]*8,24,1500),h(5,[2]*8,16,1500)]
    for x in S: assert None not in sim(x,p,p+x['n_end'],XB).values(),x['rid']
    assert all(any(max(v[0])==w for v in sim(S[1],p,p+1400,XB).values()) for w in(16,8,4,2));out('s138P',S)
def npz(n):
    import numpy as np;return {k:v for k,v in np.load(E+n+'.jsonl.j107.npz').items()}
def scheck(names):
    bad=0
    for n in names:
        d=rd(n)
        try: print(n,check(npz(n[1:] if n[0]=='b' else n),d['rows'],d.get('xb',XB)),'PASS')
        except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
    return bad
class V: bad=0
def G(n): d={r['rid']:r for r in map(json.loads,open(E+n+'.jsonl'))};return [d[x['rid']] for x in rd(n)['rows']]
def whole(s,x,y,k):
    """equal in tokens and log-probabilities over the first k steps, both runs at least that long"""
    u,v=x['st'],y['st'];t=next((t for t in range(min(len(u),len(v))) if u[t]!=v[t]),-1);m=min(len(u),len(v));ok=k>0 and m>=k and (t<0 or t>=k) and x['gen'][:k]==y['gen'][:k];V.bad+=not ok;print(f'{s}: equal in the first {k} steps ({m} in both), first other step {t}','PASS' if ok else 'FAIL');return t
def same():
    a,b,n=map(G,('s138J','s138Jb','s138Jn'));q=npz('s138J');p=len(a[0]['prompt_ids']);L=lambda *x:min(len(y['st']) for y in x)
    whole('J, unreachable cap = dyn106.py, FP16 state, KV 3 bit, no switch',a[0],n[0],max(800,L(a[0],n[0])));f=int(q['first'][1])-p;t=whole('J, small cap = J, unreachable cap, before its first 2-bit block',a[1],a[0],f)
    if t<0: V.bad+=1;print('  and never different: the switches did nothing FAIL')
    whole('J, a larger cap = J, small cap, before the first switch of the smaller',a[4],a[1],f);whole('two J rows of one cap',a[1],a[5],L(a[1],a[5]));whole('LzO, unreachable cap = joint123.py',a[2],b[0],max(800,L(a[2],b[0])));whole('LzO (arm D), small cap = joint123.py',a[3],b[1],max(800,L(a[3],b[1])))
    c=int(q['state'][1]);print(f'state converted after {c-p} steps, tokens after it {len(a[1]["gen"])-(c-p)}')
    if not(c>0 and int(q['last'][1])>c+300): V.bad+=1;print('  the text ended too early for the stages after the conversion FAIL')
    return V.bad
def samep():
    a=G('s138P');q=npz('s138P');p=len(a[0]['prompt_ids']);z=q['pw']
    for i in(1,2,4): w=z[i];f=next(n for n in range(p+1,int(q['last'][i])+1) if w[n].min()<16)-p;t=whole(f'P, row {i} = P at 16 bit throughout, before its first halving',a[i],a[0],f);V.bad+=t<0
    whole('P, real horizon = 16 bit throughout (short text)',a[3],a[0],min(len(a[3]['st']),len(a[0]['st'])));whole('two P rows of one budget',a[1],a[5],min(len(a[1]['st']),len(a[5]['st'])));s={int(v) for v in z[1,p+1:int(q['last'][1])+1].max(-1)};print('widths passed by row 1',sorted(s));V.bad+=s!={16,8,4,2};return V.bad
if __name__=='__main__':
    c,a=(sys.argv+[''])[1],sys.argv[2:];f=dict(go=go,smoke=smoke,same=same,samep=samep,check=lambda:scheck(a));assert c in f,__doc__;sys.exit(1 if f[c]() else 0)
