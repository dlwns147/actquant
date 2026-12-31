"""mk365.py [FROM NAME [DIR]] (container or host; numpy; step 365): the short spec of the parity test t365.sh = 18 rows of FROM (q179r50X0, arm X) under NAME (s365a), prompts as they are
rows   prompts under 256 tokens, pairs with the same length mod 128 first (they end blocks at the same step: cuts of several rows together)
table  row 0's table of FROM (24 entries from 1,536 tokens) put into 8 events at 384, 512, .. 1,280 tokens: three entries to one event, a head or KV unit that moves twice in them goes at once to the lower width. One table for all rows, so state heads step to 6, 4, 3, 2 bit and KV units to 3, 2
ends   200 tokens after the last event; two rows end after 300, 16 slots, so the last two rows come in there and go on out of step
cap    the most bytes a row ever holds under its table (verify179.walk), so no row ends by full memory and the bytes before the first cut are held
Never replaces a file"""
import json,os,sys,copy
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk179 as K9
from verify179 import walk
AT=[384+128*i for i in range(8)]
def events(tab):
    st=[{} for _ in AT];kv=[{} for _ in AT]
    for i,(_,e) in enumerate(tab):
        j=i*len(AT)//len(tab);assert set(e)<={'m','l'},sorted(e)
        for w,g in e.get('m',[]):
            for h in g: st[j][h]=min(w,st[j].get(h,8))
        for R,a,h,w in e.get('l',[]): kv[j][R,a,h]=min(w,kv[j].get((R,a,h),4))
    T=[]
    for n,s,k in zip(AT,st,kv):
        e={}
        if s: e['m']=[[w,sorted(h for h,v in s.items() if v==w)] for w in(6,4,3,2) if w in s.values()]
        if k: e['l']=[[*u,w] for u,w in sorted(k.items())]
        T.append([n,e])
    return T
def main(src='q179r50X0',name='s365a',out=None,rows=18,short=2):
    f=f'{out or K9.SP}/{name}.json';assert not os.path.exists(f),(f,'is there');D=json.load(open(f'{K9.SP}/{src}.json'));assert D['driver']=='joint187'
    q=[x for x in D['rows'] if len(x['prompt_ids'])<256];n=lambda x:len(x['prompt_ids'])%128;m={};[m.setdefault(n(x),[]).append(x) for x in q];q=[x for v in sorted(m.values(),key=lambda v:-len(v)) for x in v];assert len(q)>=rows,('not enough short prompts',len(q))
    X=copy.deepcopy(q[:rows]);T=events(X[0]['meta']['tab']);end=AT[-1]+200;M=0;pairs=sum(len(v)>1 for v in m.values());assert pairs
    for i,x in enumerate(X):
        p=len(x['prompt_ids']);x['n_end']=300 if i in range(rows-4,rows-2) else end-p;M=max(M,max(v[0] for v in walk(T,p,p+x['n_end'],1<<60,False).values()))
    for i,x in enumerate(X):
        p=len(x['prompt_ids']);x['meta']=dict(x['meta'],M=M,last=p+x['n_end']-1,len0=3000 if x['n_end']==300 else 1000 if i>=rows-short else 2000,tab=copy.deepcopy(T),arm=name,label='step365',by='mk365.py: the table of '+src+' in 8 events')
    D.update(rows=X,mf=16);json.dump(D,open(f,'w'));w=walk(T,len(X[0]['prompt_ids']),end,1<<60,False)
    print(f"[mk365] {f}: {rows} rows, 16 slots, cap {M}, {pairs} groups of rows with the same length mod 128; events (token, state heads by width, KV units) {[(n,{w:len(g) for w,g in e.get('m',[])},len(e.get('l',[]))) for n,e in T]}; row 0 bytes at {sorted(w)[0]} / {AT[0]} / {AT[-1]} tokens {w[sorted(w)[0]][0]} / {w[AT[0]][0]} / {w[AT[-1]][0]}")
if __name__=='__main__': main(*sys.argv[1:4])
