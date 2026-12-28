"""verify245.py = verify207.py, a head may also go UP (step 245); as there: verify207.py SPEC [OUT] (container or host; numpy; step 207): arm V's bytes and KV widths at every token against its tables, read from outside, and every step's (width, K) against OUT.s207.npz; the row ends by full memory exactly where the next block does not fit. walk() is verify179.walk with a queue length a head: state = 96 + sum of c(w) + 264 (K - 8)
A table of X in V's words (K = 8 everywhere) gives verify179.walk's numbers: checked by mk207.py"""
import json,sys,mk179 as K9
from verify179 import grid
WIN=K9.WIN
def walk(tab,k0,p,end,M,all_=True,every=True):
    T=dict((n,e) for n,e in tab);s=[8]*768;q=list(k0);u=[4]*64;o={};cost=lambda:96+sum(K9.c(w)+264*(k-8) for w,k in zip(s,q))
    for n in (range(p,end+1) if every else grid(p,end)):
        e=T.pop(n,{});assert set(e)<={'v','l'}
        for w,k,g in e.get('v',[]):
            for h in g: assert k in(0,2,4,8) and w!=s[h] and k==q[h]==8,('not a step',n,h,(s[h],q[h]),(w,k));s[h],q[h]=w,k
        for R,l,h,w in e.get('l',[]): i=K9.num(R,l,h);assert w<u[i];u[i]=w
        if e or n==p: a=cost()
        if e or n==p or n%128==0: b=a+WIN+K9.kvb(n//128,u)
        if b>M: break
        o[n]=(b,a,[u.count(w) for w in(4,3,2)])
    assert not(all_ and T),'entries after the end';return o
def main(spec,out=None):
    import numpy as np;out=out or f'{K9.OUT}/{spec}.jsonl';D=json.load(open(f'{K9.SP}/{spec}.json'));X=D['rows'];q=np.load(out+'.j107.npz');z=np.load(out+'.w179.npz');L=q['ledger'];P=q['pw'];la_=q['last'];G=[json.loads(l) for l in open(out)];t=f=0;assert [x['rid'] for x in X]==q['rids'].tolist()==[g['rid'] for g in G];S=np.load(out+'.s207.npz');assert S['k0'].tolist()==D['k0'];w=[]
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);la=int(la_[r]);g=walk(x['meta']['tab'],D['k0'],p,p+x['n_end'],x['meta']['M'],False);assert la in g and len(G[r]['gen'])==la-p+1,(x['rid'],la,max(g))
        for n in range(p+1,la+1): assert L[r,n]==g[n][0]<=x['meta']['M'] and P[r,n,:3].tolist()==g[n][2],(x['rid'],n,int(L[r,n]),g[n]);t+=1
        full=int(z['full'][r]);end=G[r]['stopped'] or len(G[r]['gen'])==x['n_end'];assert bool(full)==(not end) and (not full or full==la==max(g)),(x['rid'],'end',full,la,max(g));f+=bool(full);w+=[(r,n,h,b,k) for n,e in x['meta']['tab'] if n<=la for b,k,q_ in e.get('v',[]) for h in q_]
    assert sorted(w)==sorted(map(tuple,S['steps'].tolist())),'steps of heads are not the table'
    print(f'[verify245] {spec}: bytes (264 B a queue entry charged) and KV widths = the table at all {t} row-tokens, never over the cap; {len(w)} steps of heads over (bits, K) as in the table; {f} of {len(X)} rows ended by full memory: PASS')
if __name__=='__main__': main(*sys.argv[1:3])
