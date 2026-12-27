"""jcjs.py: N8, JC against JS (partner p77, frozen 12-27 10:0x): the same KV history, only the state's lowering differs"""
import json,random
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/pu_';V={a:{y['id']:(float(y['value']>0 and not y['hit_cap']),not y['hit_cap'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(E+f'{n}_{t}.jsonl'))} for a,n in dict(JC='d50bJC',JS='d44bJS',JK='d44bJK',K='d40bK').items()}
K=sorted(V['K']);assert all(sorted(v)==K for v in V.values());IT=sorted({k[:-2] for k in K});random.seed(0);B=[[random.choice(IT) for _ in IT] for _ in range(4000)]
def ci(f,I=IT):
    s={i:(f(i+'#1')+f(i+'#2'))/2 for i in I};q=sorted(100*sum(s[i] for i in b if i in s)/max(1,sum(i in s for i in b)) for b in B);return f'{100*sum(s.values())/len(s):+.1f} [{q[100]:.1f}, {q[3899]:.1f}]'
for a,c in(('JC','JS'),('JC','JK'),('JC','K')):
    b=[k for k in K if V[a][k][1] and V[c][k][1]];print(a,'-',c,ci(lambda k:V[a][k][0]-V[c][k][0]),*[t+' '+ci(lambda k:V[a][k][0]-V[c][k][0],[i for i in IT if V['K'][i+'#1'][3]==t]) for t in('math','zebra')],'both ended',len(b),[sum(V[x][k][0] for k in b) for x in(a,c)],'tokens',[round(sum(V[x][k][2] for k in b)/len(b)) for x in(a,c)])
