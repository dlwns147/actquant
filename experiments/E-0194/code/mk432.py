"""mk432.py [write] (host; step 432, round i52): DOES LOWERING THE STATE'S WIDTHS COST ANSWERS? = arm Ok of step 399 (counters: Ok - Og -0.25 [-1.31, 0.79] lines) on the main cells
 Ok  Og with the state LEFT AT 8 BIT (the one head of 768 that Og first takes to 2 bit goes there at Og's first state cut: the launcher wants a low store at work), KV cuts at Og's tokens, ended at Og's own last token, above the cap by ledger. Diagnostic: no memory-equal row, never told as performance
 Or  the same on Ov's seeds      kp4Ok kp8Ok kp6Ok  the same for KOR logic (both draws in a spec)
Same program, slots, seeds, prompts as Og, Ov, kp?Og; so texts are the same up to the first state cut (checked after the run, prefix432.py)
DIFFERS: state widths after the first state cut (767 heads), nothing else. M is the largest ledger sum up to Og's last token; where that would let a text run on, n_end is set to Og's last token
Reading frozen in read432.py"""
import json,sys,mk179 as K9,mk386 as X,sched179 as S,verify179 as V
big=1<<28;W=lambda t,p,L,M:V.walk(t,p,p+L,M,False,False)
def one(tab,p,L,M):
    h0=next(h for n,e in tab for w,g in e.get('m',[]) if w==2 for h in g);n0=next(n for n,e in tab if 'm' in e);r=max(W(tab,p,L,M))
    E=[(n,'k',K9.num(R,l,h),w) for n,e in tab for R,l,h,w in e.get('l',[])]+[(n0,'s',h0,2)];t=X.J(S.table(sorted(E,key=lambda e:e[0]),'Q'));a=W(t,p,L,big);m=max(b for n,(b,*_) in a.items() if n<=r);q=max(W(t,p,L,m))
    f=W(tab,p,L,M);assert all(a[n][2]==f[n][2] for n in f),'KV widths differ from Og';return t,m,r,q
for src,new in(('u50Og0','u50Ok0'),('u50Og1','u50Ok1'),('u50Ov0','u50Or0'),('u50Ov1','u50Or1'),('kp4Og','kp4Ok'),('kp8Og','kp8Ok'),('kp6Og','kp6Ok')):
    D=json.load(open(f'{K9.SP}/q179{src}.json'));memo={};a,b=src.rstrip('01'),new.rstrip('01');cut=0
    for y in D['rows']:
        m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];k=(p,L,m['M'],json.dumps(m['tab']))
        if k not in memo: memo[k]=one(m['tab'],p,L,m['M'])
        t,M,r,q=memo[k];assert y['rid'].count('79'+a)==1;y['rid']=y['rid'].replace('79'+a,'79'+b);m.update(tab=t,M=M,arm='d79'+b,label='step432',by='step 432: Og, state kept at 8 bit, same KV cuts and last token, above the cap')
        if q!=r: y['n_end']=r-p;m['last']=r;cut+=1
        assert all(n<=p+y['n_end'] for n,_ in t)
    print(new,len(D['rows']),'rows',D['driver'],'| wall',min(v[2]-k[0] for k,v in memo.items()),max(v[2]-k[0] for k,v in memo.items()),'| M %.1f to %.1f MB, Og %.1f'%(min(v[1] for v in memo.values())/2**20,max(v[1] for v in memo.values())/2**20,max(k[2] for k in memo)/2**20),'| n_end set to the wall in',cut,'rows')
    if 'write' in sys.argv: json.dump(D,open(f'{K9.SP}/q179{new}.json','x'))
