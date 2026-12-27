"""reach190.py RATIO CLASS OURS RIVAL (= reach179.py for any two arms, RIVAL = a PM-KVQ arm) : splits R - PM-KVQ (partner p94, 12-28; told beside, no verdict). For each prompt PM-KVQ's memory ends at a fixed token; R's text counts only if it is right by that token
  total = (R by P's limit - P) = done sooner or more often at the same length + (R - R by P's limit) = longer reach. P's limit from its byte rule (mk179.py), checked against every text P lost to full memory. 95 %: resampled items, both seeds together"""
import json,sys,numpy as np,mk179 as K
r,c,A,Q=sys.argv[1:5];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
R,P=[json.load(open(D+f'side_q179{c}{r}{a}.json'))['rows'] for a in (A,Q)];assert set(R)==set(P) and len(R)==400
lim=lambda x:128*(K.nbp(x['M'])+1)-x['p']
d={x['n']-lim(x) for x in P.values() if x['full']};print('P texts cut by full memory',sum(x['full']>0 for x in P.values()),'; length - byte rule:',d);assert len(d)<=1;d=d.pop() if d else 0
J=sorted({i[:-2] for i in R});g=lambda f:np.array([(f(j+'#1')+f(j+'#2'))/2 for j in J])*100
p=g(lambda i:P[i]['right']);full=g(lambda i:R[i]['right']);by=g(lambda i:R[i]['right']*(R[i]['n']<=lim(R[i])+d));I=np.random.default_rng(0).integers(0,200,(10000,200))
def s(n,v): b=v[I].mean(1);print(f'  {n:42s}{v.mean():+7.2f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]')
print(f'.{r} {c}: right {Q} {p.mean():.1f}, {A} by its limit {by.mean():.1f}, {A} {full.mean():.1f}');s('R - P',full-p);s('at P\'s length limit',by-p);s('longer reach',full-by)
