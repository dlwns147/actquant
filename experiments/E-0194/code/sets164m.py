"""sets164m.py (host): head sets of the confirming forks f164m (A2, state only) -> sets164m.json. Chosen from the prices of the 16 FIT texts alone; forecasts beside them from the prices of the withheld half and of all 32. Run again once p164h is in (before the specs are made)
 S6 S4 SL      one set of heads, the 60 with the dearest 8 > 6 step among those both widths serve and whose last width is below 4, at 6, at 4, at last: shape of the price over the width
 M? L?         ? = budget 4.5, 5.5, 6.5 MB, same bytes within one head. M = the price's choice with 6, 4 and last allowed (solve164m queue); L = the price's choice with last only (what the search does today)
 D6 Blo Bhi    order: D6 = the 350 heads with the dearest 8 > 6 step, at 6 bit. Blo, Bhi = heads at their last width (some are in D6 too), the same bytes, neighbours in the ranking, priced at 1/3 and at 3 times D6. M is cheaper than L by construction, so that pair tests the choice; here the price names the middle width once and the last width once, and no constant rule gets both"""
import json,os,numpy as np
import price164 as P4,solve164m as S
P,D,use,src=S.load();w=P['width'].astype(int);A={r:S.levels(P4.widths(r)[0]) for r in('fit','test',None)};d=A['fit'];B=(4.5e6,5.5e6,6.5e6);by=lambda q:sum(S.cost(8)-S.cost(int(v)) for x,v in q.items())
def pre(Q,b):
    t={};s=0.
    for x,v,f,_ in Q:
        if s+f>b: continue
        t[x]=v;s+=f
        if b-s<1400: break
    return t
c=[x for x in range(768) if w[x]<4 and use[6][x] and use[4][x]];s=sorted(sorted(c,key=lambda x:-d[x,3])[:60]);R={'S6':{x:6 for x in s},'S4':{x:4 for x in s},'SL':{x:int(w[x]) for x in s}};qm,ql=S.squeue(d,w,use,1),S.squeue(d,w,use,0)
for b in B:
    for n,q in(('M',qm),('L',ql)): R[f'{n}{b/1e6:g}']=pre(q,b)
D6=sorted([x for x in range(768) if w[x]<6 and use[6][x]],key=lambda x:-d[x,3])[:350];R['D6']={x:6 for x in D6};b0=by(R['D6']);p0=sum(d[x,3] for x in D6);q=[z for z in ql];W=[]
for i in range(len(q)): t=pre(q[i:],b0);abs(by(t)-b0)<9000 and W.append((sum(d[x,S.IX[v]] for x,v in t.items())/p0,t))
for n,r in(('Blo',1/3),('Bhi',3.)): R[n]=min(W,key=lambda z:abs(np.log(max(z[0],1e-9)/r)))[1]
SV=P4.PR.surv(H=8192,scale=12288);G=[P4.Price(P,300,SV).G(n)[0] for n in(1024,4096)];dm=lambda q,a:sum(a[x,S.IX[int(v)]] for x,v in q.items());o=dict(source=src,rows={},forecast={})
print('source',src,'| nats above the floor at an early / a late event (prompt 300, event 1,024 / 4,096), prices of: fit half | withheld half | all; MB; heads at 6 / 4 / last')
for n,q in R.items():
    o['rows'][n]={'6':sorted(x for x,v in q.items() if v==6 and w[x]!=6),'4':sorted(x for x,v in q.items() if v==4 and w[x]!=4),'L':sorted(x for x,v in q.items() if v==w[x])};assert sum(map(len,o['rows'][n].values()))==len(q);f=[[dm(q,A[r])*g for g in G] for r in A];o['forecast'][n]=dict(bytes=by(q),nats=f);print(f'  {n:5} '+' | '.join(f'{a:.2f} / {b:.2f}' for a,b in f)+f' ; {by(q)/1e6:.3f} ; '+' / '.join(str(len(v)) for v in o['rows'][n].values()))
json.dump(o,open('sets164m.json','w'))
