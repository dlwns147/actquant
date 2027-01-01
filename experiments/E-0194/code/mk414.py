"""mk414.py CELL=BYTES .. [write] (host; CELL r50 u50): step 414 (owed 2, 92; CHARTER D1 'at equal measured PEAK memory'): arm O1 = the method Og with its cap lowered by the bytes a text it held MORE than PM-KVQ on GGA+PW @5 (arm H) in the measured torch peak of step 413 (state cuts one by one, 100 slots). The same steps in the same order as Og, each only when the next token does not fit the lower cap; meta.M = the lower cap, so a text ends where that is full
FROZEN 2027-01-01 23:4x before any output: right % over 200 items x 2 seeds a cell, paired by item, 95 %. O1 - H a cell and the two cells with equal weight: AHEAD AT EQUAL MEASURED PEAK = interval above 0; else not shown. Told as longer reach (pool202), never as content. H's rows are on file and stay
CHECK here: with BYTES 0 the same builder must give Og's own reach and bytes near Og's at every boundary"""
import json,sys,numpy as np
AV,sys.argv=sys.argv,sys.argv[:1];import mk391c as B
K9,S,V,J=B.K9,B.S,B.V,B.J
def seq(tab):
    """Og's steps in order; inside one token's event state and KV steps are spread evenly (their order there is not on record)"""
    o=[];u=[4]*64
    for n,e in tab:
        a=[('s',h,w) for w,g in e.get('m',[]) for h in g];b=[]
        for R,l,h,w in e.get('l',[]): i=K9.num(R,l,h);b+=[('k',i,x) for x in range(u[i]-1,w-1,-1)];u[i]=w
        o+=[x for _,x in sorted([((i+.5)/len(a),x) for i,x in enumerate(a)]+[((i+.5)/len(b),x) for i,x in enumerate(b)],key=lambda z:z[0])]
    return o
def build(Q,p,L,M):
    s=[8]*768;u=[4]*64;i=0;E=[]
    for n in S.grid(p,p+L):
        new={};a=96+sum(map(K9.c,s))+K9.WIN;kv=K9.kvb(n//128,u)
        while a+kv>M and i<len(Q):
            k,h,w=Q[i];i+=1
            if k=='s': a+=K9.c(w)-K9.c(s[h]);s[h]=w
            else: u[h]=w;kv=K9.kvb(n//128,u)
            new[k,h]=w
        if a+kv>M: return E,n-1
        E+=[(n,k,h,w) for (k,h),w in new.items()]
    return E,p+L
for arg in [a for a in AV[1:] if a!='write']:
    c,dl=arg.split('=');dl=int(dl);memo={};T=[]
    for k in '01':
        D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));R=[]
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
            if key not in memo:
                Q=seq(m['tab']);w0=V.walk(m['tab'],p,p+L,m['M'],False,False);M=m['M']-dl;e,r=build(Q,p,L,M);t=J(S.table(e,'Q'));w=V.walk(t,p,p+L,M,False,False);assert all(v[0]<=M for v in w.values()) and (max(w)==p+L or max(w)>=r-127),(max(w),r)
                memo[key]=t,M;n9=[n for n in w if n in w0];T.append((max(w0)-p,max(w)-p,t[0][0]-p,m['tab'][0][0]-p,np.mean([w[n][1]/w0[n][1] for n in n9]),np.mean([abs(w[n][1]-w0[n][1]) for n in n9])/1e6))
            z=J(y);assert z['rid'].count('79'+c+'Og')==1;z['rid']=z['rid'].replace('79'+c+'Og','79'+c+'O1');z['meta'].update(tab=memo[key][0],M=memo[key][1],arm='d79'+c+'O1',label='step414',by=f"step 414: Og's steps in Og's order under a cap {dl} B lower (measured peak = PM-KVQ on @5)");R.append(z)
        if 'write' in AV: json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R),open(f'{K9.SP}/q179{c}O1{k}.json','x'))
    v=np.array(T);print(c,dl,len(memo),'tables: reach Og %.0f, O1 %.0f new tokens | first step O1 %.0f, Og %.0f | state bytes O1 / Og %.3f, mean gap %.2f MB'%tuple(v[:,[0,1,2,3,4,5]].mean(0)))
