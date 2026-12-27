"""read152.py (host): step 152, N8, two seeds: JL (state lowered last) - JK, rule frozen in plan.md before any output"""
import json,random,sys
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';import os
def rd(a):
    o={}
    for t in('math','zebra'):
        f=E+f"E-0194/b/results/pu_{dict(JK='d44bJK',JL='d52bJL')[a]}_{t}.jsonl"
        if os.path.exists(f):
            for y in map(json.loads,open(f)): o[y['id']]=(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen'],t)
    return o
V={a:rd(a) for a in('JK','JL')};Q=sorted(V['JK']);assert Q==sorted(V['JL']);IT=sorted({k.rsplit('#',1)[0] for k in Q});assert len(Q)==2*len(IT)
random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)]
def ci(f,I=None):
    I=I or IT;s={i:(f(i+'#1')+f(i+'#2'))/2 for i in I};q=sorted(100*sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b)) for b in B);return 100*sum(s.values())/len(s),q[100],q[3899]
p=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]';T={i:V['JK'][i+'#1'][3] for i in IT}
for a in V:
    for t in(None,'math','zebra'):
        k=[q for q in Q if t in(None,T[q[:-2]])]
        if k: print(a,t or 'all',len(k),'right %.1f ended %.1f mean tokens %.0f'%(100*sum(V[a][q][0] for q in k)/len(k),100*sum(V[a][q][1] for q in k)/len(k),sum(V[a][q][2] for q in k)/len(k)),'by seed',[round(100*sum(V[a][q][0] for q in k if q[-1]==s)/len(k)*2,1) for s in '12'])
d=lambda k:V['JL'][k][0]-V['JK'][k][0];m=ci(d);print('JL - JK right',p(m),'| ended',p(ci(lambda k:V['JL'][k][1]-V['JK'][k][1])),*[f'| {t} '+p(ci(d,[i for i in IT if T[i]==t])) for t in('math','zebra') if t in T.values()])
b=[k for k in Q if V['JK'][k][1] and V['JL'][k][1]];print('both ended',len(b),'right JL / JK',[sum(V[a][k][0] for k in b) for a in('JL','JK')],'tokens',[round(sum(V[a][k][2] for k in b)/len(b)) for a in('JL','JK')],'| only JL ended',len([k for k in Q if V['JL'][k][1]>V['JK'][k][1]]),'only JK',len([k for k in Q if V['JL'][k][1]<V['JK'][k][1]]))
print('FROZEN:','LATER IS BETTER' if m[1]>0 else 'LATER IS WORSE' if m[2]<0 else 'SEARCH CLOSED' if m[2]<2 else 'OPEN, JK stays')
