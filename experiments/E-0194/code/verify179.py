"""verify179.py SPEC OUT (container or host; numpy): bytes and KV widths of a run of joint179w.py against its tables read from outside, at every token; ends by full memory exactly where the next block does not fit. walk() is also sched179.py's own check"""
import json,os,sys;import mk179 as K9
WIN=K9.WIN
def grid(p,end): return [p]+[n for n in range(128,end+1,128) if n>p]
def walk(tab,p,end,M,all_=True,every=True):
    """the same table read from outside: {n: (bytes, state bytes, KV widths)}; a head only goes down"""
    T=dict((n,e) for n,e in tab);s=[8]*768;u=[4]*64;o={}
    for n in (range(p,end+1) if every else grid(p,end)):      # every=False: only where bytes can change
        e=T.pop(n,{})
        for w,g in e.get('m',[])+[[None,g] for g in e.get('s',[])]:
            for h in g: v=int(K9.W2[h]) if w is None else w;assert v<s[h];s[h]=v
        for R,l,h,w in e.get('l',[]): i=K9.num(R,l,h);assert w<u[i];u[i]=w
        if e or n==p: a=96+sum(map(K9.c,s))
        if e or n==p or n%128==0: b=a+WIN+K9.kvb(n//128,u)      # nothing else changes the bytes
        if b>M: break
        o[n]=(b,a,[u.count(w) for w in(4,3,2)])
    assert not(all_ and T),'entries after the end';return o
def main(spec,out):
    import numpy as np;X=json.load(open(f'{K9.SP}/{spec}.json'))['rows'];q=np.load(out+'.j107.npz');z=np.load(out+'.w179.npz');L=q['ledger'];P=q['pw'];la_=q['last'];G=[json.loads(l) for l in open(out)];t=f=0;assert [x['rid'] for x in X]==q['rids'].tolist()==[g['rid'] for g in G]
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);la=int(la_[r]);g=walk(x['meta']['tab'],p,p+x['n_end'],x['meta']['M'],False);assert la in g and len(G[r]['gen'])==la-p+1,(x['rid'],la,max(g))
        for n in range(p+1,la+1): assert L[r,n]==g[n][0]<=x['meta']['M'] and P[r,n,:3].tolist()==g[n][2],(x['rid'],n,int(L[r,n]),g[n]);t+=1
        full=int(z['full'][r]);end=G[r]['stopped'] or len(G[r]['gen'])==x['n_end'];assert bool(full)==(not end) and (not full or full==la==max(g)),(x['rid'],'end',full,la,max(g));f+=bool(full)
    print(f'[verify179] {spec}: bytes and widths = the table at all {t} row-tokens, never over the cap; {f} of {len(X)} rows ended by full memory: PASS')
if __name__=='__main__': main(*sys.argv[1:3])
