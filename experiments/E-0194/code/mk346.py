"""mk346.py [FROM NAME] (host; step 346): the short spec of k346t.sh = the first 18 rows of FROM (q179kd1G) under NAME (s346a), prompts whole (6,655 tokens), one table for all rows
table  FROM's 72 entries put together, in their order, into the fewest events in which no head and no KV unit moves twice; event 1 at the prompt's end (start()), event 2 one token later (first block that ends, 6,656), then one every 128 tokens. So all rows cut at the same steps, state and KV, down to FROM's last plan
rows   16 slots; rows 2 and 5 end after 300 tokens, rows 16 and 17 take their slots and go on out of step with the others
cap    the most bytes the table ever holds: a cut is due at every event and no row ends by full memory
Held by verify207.walk before it is written. Never replaces a file"""
import json,os,sys,copy
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk179 as K9
from verify207 import walk
def events(tab):
    E=[]
    for _,e in tab:
        v={h:(w,k) for w,k,g in e.get('v',[]) for h in g};l={(R,a,h):w for R,a,h,w in e.get('l',[])}
        # units of one entry may each go anywhere after their own last move; the entry stays whole so that the order is FROM's
        if E and not(set(v)&set(E[-1][0]) or set(l)&set(E[-1][1])): E[-1][0].update(v);E[-1][1].update(l)
        else: E.append((v,l))
    return E
def main(src='q179kd1G',name='s346a',rows=18,slots=16,short=(2,5)):
    f=f'{K9.SP}/{name}.json';assert not os.path.exists(f),(f,'is there');D=json.load(open(f'{K9.SP}/{src}.json'));X=D['rows'][:rows];tab=X[0]['meta']['tab'];p=len(X[0]['prompt_ids']);assert all(x['meta']['tab']==tab and len(x['prompt_ids'])==p for x in X)
    E=events(tab);b=128*(p//128+1);at=[p]+[b+128*i for i in range(len(E)-1)];T=[]
    for n,(v,l) in zip(at,E):
        g={};[g.setdefault(z,[]).append(h) for h,z in sorted(v.items())];e={}
        if g: e['v']=[[w,k,hs] for (w,k),hs in sorted(g.items(),reverse=True)]
        if l: e['l']=[[*u,w] for u,w in sorted(l.items())]
        T.append([n,e])
    end=at[-1]+200-p;W=walk(T,D['k0'],p,p+end,1<<60);M=max(v[0] for v in W.values())
    for i,x in enumerate(X): x['rid']=x['rid'].rsplit('_',1)[0]+'_'+name;x['n_end']=300 if i in short else end;x['meta']=dict(x['meta'],M=M,last=p+x['n_end']-1,len0=end,tab=copy.deepcopy(T),arm=name,label='step346',by='mk346.py: the table of '+src+' in a few events')
    D.update(rows=X,mf=slots);json.dump(D,open(f,'w'));a=[(n,sum(len(g) for *_,g in e.get('v',[])),len(e.get('l',[]))) for n,e in T]
    print(f'[mk346] {f}: {rows} rows, {slots} slots, cap {M}, at most {end} new tokens; {len(T)} events (token, state heads, KV units): {a}; bytes at the first token {W[p][0]}, at the last {W[max(W)][0]}, KV units at 4 / 3 / 2 bit there {W[max(W)][2]}')
if __name__=='__main__': main(*sys.argv[1:3])
