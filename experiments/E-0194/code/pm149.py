"""pm149.py: N8, two seeds, joint arms against PM-KVQ (post hoc table; counting, items resampled as read144)"""
import json,random
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/pu_';V={}
for a,n in dict(P='d40bP',K='d40bK',JS='d44bJS',JK='d44bJK').items(): V[a]={y['id']:(y['value'],not y['hit_cap'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(E+f'{n}_{t}.jsonl'))}
K=sorted(V['P']);assert all(sorted(v)==K for v in V.values());IT=sorted({k.split('#')[0] for k in K});random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)];print(len(IT),'items',len(K),'texts')
def ci(f,I):
    s={i:(f(i+'#1')+f(i+'#2'))/2 for i in I};q=sorted(100*sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b)) for b in B);return f'{100*sum(s.values())/len(s):+.1f} [{q[100]:.1f}, {q[3899]:.1f}]'
for a in('K','JS','JK'):
    b=[k for k in K if V[a][k][1] and V['P'][k][1]];print(a,'- P right',ci(lambda k:V[a][k][0]-V['P'][k][0],IT),*[t+' '+ci(lambda k:V[a][k][0]-V['P'][k][0],[i for i in IT if V['P'][i+'#1'][3]==t]) for t in('math','zebra')],'both ended',len(b),[sum(V[x][k][0] for k in b) for x in(a,'P')],'tokens',[round(sum(V[x][k][2] for k in b)/len(b)) for x in(a,'P')])
