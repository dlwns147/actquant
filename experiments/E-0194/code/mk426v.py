"""mk426v.py = mk426.py at 16K (OPEN rule of read426.py: once, then parked), Og and Op only (Of has no 16K rows). mk426.py [--write] (host; step 426, decision i46: Codex's test): the two draws of each plan answer at ONE common deadline, each on its OWN saved text replayed under its OWN schedule and write rule (hist / t_b, as mkfa320.py), so agreement is read without who ends first. Qwen3.5-4B, 8K, .50, 200 items x 2 draws; Og (method), Op (our head order), Of (once in 9 writes), Oz (nothing lowered, above the cap: reference).
L (new tokens kept, one an item for all arms and draws) = the last multiple of 512 strictly before min(own </think> of every draw, its length where it never closed, reach of Og / Op / Of under the cap - 1,024 - close). Used only if L lies after the first cut of Og, Op and Of.
One sampled answer a text (engine's own sampler, seed + 7919; Codex asked for greedy, which the engine does not offer), up to 1,024 tokens, plain close.
Reader read426.py, rule frozen there before any run."""
import json,sys,os,numpy as np
import mkfa320 as F
D=F.D;B=F.B;SP=F.SP;TE=F.TE;ARMS=('Og','Op');RES=1024
def load(a,s):
    d=json.load(open(f'{SP}q179v50{a}{s}.json'));G={q['rid']:q for q in F.lines(f'{B}q179v50{a}{s}.jsonl')};o={}
    for r in d['rows']:
        q=G[r['rid']];assert q['prompt_ids']==r['prompt_ids'] and not r['hist'];o[r['meta']['item'],r['meta']['task']]=(r,q['gen'])
    return {k:v for k,v in d.items() if k!='rows'},o
def reach(H,r,T):
    p=len(r['prompt_ids']);m=r['meta']
    W=F.walk_v(m['tab'],H['k0'],p,p+T,m['M'],False,every=False) if m.get('wr')=='fill' else F.walk_m(m['tab'],p,p+T,m['M'],False,every=False)
    return min((max(W)//128+1)*128-1,p+T)-p
if __name__=='__main__':
    T=F.tok();A={(a,s):load(a,s) for a in ARMS for s in '01'};I=sorted(A['Og','0'][1]);assert all(sorted(o)==I for _,o in A.values());L={};why={}
    for i in I:
        c={}
        for (a,s),(H,o) in A.items():
            r,g=o[i];c[a+s]=g.index(TE) if TE in g else len(g)
            if a!='Oz': c['reach '+a+s]=reach(H,r,r['n_end'])-RES-4
        w=min(c,key=c.get);l=(c[w]-1)//512*512;p=len(A['Og','0'][1][i][0]['prompt_ids'])
        cut=max(min(n for n,_ in A[a,'0'][1][i][0]['meta']['tab'] if n>p)-p for a in('Og','Op'))
        why[i]=(w,l,cut)
        if l>cut: L[i]=l
    import collections
    print('items',len(I),'used',len(L),{t:sum(k[1]==t for k in L) for t in('math','zebra')},'L 10/50/90 %',np.percentile(list(L.values()),[10,50,90]),'first cut median',np.median([v[2] for v in why.values()]),'tokens past the first cut, median',np.median([v[1]-v[2] for k,v in why.items() if k in L]))
    print('L set by',collections.Counter(v[0] for v in why.values()).most_common())
    tot=0
    for (a,s),(H,o) in A.items():
        R=[]
        for i in L:
            r,g=o[i];p=len(r['prompt_ids']);pre=g[:L[i]];assert len(pre)==L[i] and TE not in pre;h=pre+F.close_ids(T,pre,'plain');n=len(h)+RES
            if a!='Oz': assert reach(H,r,n)==n,(i,a)
            m=dict(r['meta'],len0=n,last=p+n,fa=L[i],label='step426v');R.append(dict(r,rid=r['rid']+'_f426',hist=h,t_b=len(h),n_end=n,seed=r['seed']+7919,meta=m));tot+=n
        d=dict(H,rows=R)
        if '--write' in sys.argv:
            f=f'{SP}q179v50{a}{s}f.json'
            with open(f,'x') as q: json.dump(d,q)
            print('written',f,len(R),H['driver'])
    print('tokens at most %.1f M'%(tot/1e6))
