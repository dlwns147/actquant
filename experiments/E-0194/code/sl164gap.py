"""sl164gap.py: how much a longer clock improves SL* of the replay (8 of the 16 withheld texts, caps A and B alternating, 420 s program + 210 s search against 60 + 30). Scratch check, prints only"""
import sys,os
import sl164 as L,numpy as np,multiprocessing as mp
def f(a):
    p,s=a;A=L.PR.Price(P,p,L.PR.surv(H=8192,scale=12288));c=L.Q.Case(A,p,L.F.L,int(L.MK.M.cap(p,L.F.L)*(1+s)));_,_,_,o=L.both(c,60.);x,i=L.slast(c,420.);return f'{p} {s} SL* {o["cost"]:.4f} (gap {o["gap"]:.1e}) -> {i["cost"]:.4f} (gap {i["gap"]:.1e}, {i["by"][:40]}), lower by {100*(1-i["cost"]/o["cost"]):.2f} %'
P=L.PR.prices(np.load(L.PR.OUT));p=sorted(len(z[0]['prompt_ids']) for z in L.F.design() if z[1]=='test')[::2]
with mp.get_context('fork').Pool(8) as q:
    for t in q.imap(f,[(n,.05*(i%2)) for i,n in enumerate(p)],1): print(t,flush=True)
