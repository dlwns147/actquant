"""reach376.py RATIO CLASS LEAD = reach361.py with the leading arm named (p184); reach361.py RATIO CLASS (host): reach190.py's split for step 361 against every PM-KVQ arm (N A H I), length limit of a row from its own spec (meta.pmk.nb, mk214.holds). p178. Post hoc, told beside; 98.75 % intervals (four rivals), items resampled, both seeds together"""
import json,sys,numpy as np
r,c,W=sys.argv[1:4];B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';L=lambda a:json.load(open(B+f'E-0194/b/results/side_q179{c}{r}{a}.json'))['rows'];X=L(W);J=sorted({i[:-2] for i in X});I=np.random.default_rng(0).integers(0,len(J),(20000,len(J)))
key=lambda rid:rid
for a in 'NAHI':
    P=L(a);h={}
    for s in '01':
        for x in json.load(open(B+f'E-0191/specs/q179{c}{r}{a}{s}.json'))['rows']: p=len(x['prompt_ids']);h[p,len(h)]=0;h.setdefault('byp',{}).setdefault(p,set()).add(min(p+x['n_end'],128*x['meta']['pmk']['nb']+127)-p)
    g=h['byp'];assert all(len(v)==1 for v in g.values()),'two limits for one prompt length';lim=lambda x:next(iter(g[x['p']]))
    d={x['n']-lim(x) for x in P.values() if x['full']};assert len(d)<=1,d;d=d.pop() if d else 0
    m=lambda f:np.array([(f(j+'#1')+f(j+'#2'))/2 for j in J])*100;p=m(lambda i:P[i]['right']);full=m(lambda i:X[i]['right']);by=m(lambda i:X[i]['right']*(X[i]['n']<=lim(X[i])+d))
    t=lambda v:f"{v.mean():+.1f} [{np.percentile(v[I].mean(1),.625):.1f}, {np.percentile(v[I].mean(1),99.375):.1f}]"
    print(f"{c}{r} {W} - {a}: {t(full-p)} = by {a}'s own length limit {t(by-p)} ({by.mean():.1f} against {p.mean():.1f}) + longer reach {t(full-by)} | median limit {np.median([lim(x) for x in X.values()]):.0f} tokens, offset {d}")
