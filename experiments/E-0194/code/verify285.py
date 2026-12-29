"""verify285.py SPEC [OUT] | table SPEC.. (container or host; numpy; step 285): bytes and KV widths at every token against the tables of (bits, key rows), read from outside, and every step against OUT.s285.npz; the row ends by full memory exactly where the next block does not fit. table: the specs' tables alone, no run
Own formula, not the driver's: a head holds, for each kept key, 128 codes of b bit, its scales (FP16; 4 of them at 2 bit, else 1) and 8 queue bytes; whatever r is, 128 column scales (FP16), 8 queue entries of 128 value bytes and 2 FP32 scales. Charged by "ledger" as it is, by "page" the codes and the rest in 256 B pages of their own and 4 B for each page
Rows dropped never come back: r and the width only fall in the steps done, and state285.py's own look at the stored rows found nothing in them"""
import json,sys,mk179 as K9
WIN=K9.WIN
def codes(b,r): return r*128*b//8
def rest(b,r): return r*(2*(4 if b==2 else 1)+8)+128*2+8*128+8*2*4
def cost(b,r,by): c,q=codes(b,r),rest(b,r);return c+q if by=='ledger' or (by=='mix' and r==128) else sum((x+255)//256*260 for x in(c,q))
def walk(tab,p,end,M,by,all_=True):
    """{n: (bytes, state bytes, KV widths)}"""
    assert by in('page','ledger','mix');T=dict((n,e) for n,e in tab);s=[(8,128)]*768;u=[4]*64;o={}
    for n in range(p,end+1):
        e=T.pop(n,{});assert set(e)<={'w','l'};seen=set()
        for w,k,g in e.get('w',[]):
            for h in g: assert h not in seen and w in(8,6,4,3,2) and k in(128,112,96,80,64,48) and w<=s[h][0] and k<=s[h][1] and cost(w,k,by)<cost(*s[h],by),('not a step down',n,h,s[h],(w,k));seen.add(h);s[h]=(w,k)
        for R,l,h,w in e.get('l',[]): i=K9.num(R,l,h);assert w<u[i];u[i]=w
        if e or n==p: a=96+sum(cost(*x,by) for x in s)
        if e or n==p or n%128==0: b=a+WIN+K9.kvb(n//128,u)
        if b>M: break
        o[n]=(b,a,[u.count(w) for w in(4,3,2)])
    assert not(all_ and T),'entries after the end';return o
def main(spec,out=None):
    import numpy as np;out=out or f'{K9.OUT}/{spec}.jsonl';D=json.load(open(f'{K9.SP}/{spec}.json'));X=D['rows'];q=np.load(out+'.j107.npz');z=np.load(out+'.w179.npz');L=q['ledger'];P=q['pw'];la_=q['last'];G=[json.loads(l) for l in open(out)];t=f=0;assert [x['rid'] for x in X]==q['rids'].tolist()==[g['rid'] for g in G];S=np.load(out+'.s285.npz');w=[]
    for r,x in enumerate(X):
        by=x['meta'].get('by285') or D['by'];p=len(x['prompt_ids']);la=int(la_[r]);g=walk(x['meta']['tab'],p,p+x['n_end'],x['meta']['M'],by,False);assert la in g and len(G[r]['gen'])==la-p+1,(x['rid'],la,max(g))
        for n in range(p+1,la+1): assert L[r,n]==g[n][0]<=x['meta']['M'] and P[r,n,:3].tolist()==g[n][2],(x['rid'],n,int(L[r,n]),g[n]);t+=1
        full=int(z['full'][r]);end=G[r]['stopped'] or len(G[r]['gen'])==x['n_end'];assert bool(full)==(not end) and (not full or full==la==max(g)),(x['rid'],'end',full,la,max(g));f+=bool(full);w+=[(r,n,h,b,k) for n,e in x['meta']['tab'] if n<=la for b,k,q_ in e.get('w',[]) for h in q_]
    d=sorted(map(tuple,S['steps'].tolist()));assert sorted(w)==d,'steps of heads are not the table'
    at={}
    for r,n,h,b,k in d: b0,k0=at.get((r,h),(8,128));assert b<=b0 and k<=k0 and (b,k)!=(b0,k0),('rows or bits came back',r,n,h);at[r,h]=(b,k)
    c=dict(zip(S['chk_names'].tolist(),S['chk'].tolist()));assert all(c[k]==0 for k in('scale','decoded','back','bad')),('dropped rows are not empty',c)
    print(f'[verify285] {spec}: bytes (bookkeeping: codes and rest of the kept rows) and KV widths = the table at all {t} row-tokens, never over the cap; {len(w)} steps of heads over (bits, key rows) as in the table, {sum(k<128 for *_,k in d)} of them with rows dropped, none came back; {f} of {len(X)} rows ended by full memory: PASS')
def table(spec):
    D=json.load(open(f'{K9.SP}/{spec}.json'));f=n=0;mx=[]
    for x in D['rows']:
        p=len(x['prompt_ids']);T=x['meta']['tab'];g=walk(T,p,p+x['n_end'],x['meta']['M'],x['meta'].get('by285') or D['by'],False);f+=max(g)<p+x['n_end']-1;n+=sum(len(h) for _,e in T for *_,h in e.get('w',[]));mx.append(max(v[0] for v in g.values())/x['meta']['M'])
        assert all(t%128==0 and t>p and t>=256 or t==p for t,_ in T) and any('l' in e for _,e in T),('Unit takes such a table?',x['rid'])
    print(f'[table285] {spec}: {len(D["rows"])} rows, {n} steps of heads, all go down in width or rows and in bytes; {f} rows end by full memory; bytes at most {max(m for m in mx if m<=1):.4f} of a cap')
if __name__=='__main__': [table(q) for q in sys.argv[2:]] if sys.argv[1]=='table' else main(*sys.argv[1:3])
