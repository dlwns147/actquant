"""read110.py: step 110 (host), written before any plan's output existed. Damage of the plans made from G, I, H on 32 fresh texts, lane without KV narrowing, mean over s; paired bootstrap over texts, 10,000 draws. Frozen reading: plan.md 'Step 110'."""
import os,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/n110_%s.jsonl.n103.npz';N='G7 I7 H7 H7g HX1017 A2 G8 H8 H8g U4S'.split();D={};B={};tx=None
W=np.random.default_rng(1100).multinomial(32,np.full(32,1/32),10000)/32
for p in N:
    if not os.path.exists(R%p): print('missing',p);continue
    z=np.load(R%p);assert str(z['plan'])==p and bool(z['ok']);l=z['lanes'].tolist();assert l==['none'],l;t=[str(x) for x in z['texts']];o=np.argsort(t);t=sorted(t);assert tx in(None,t) and len(set(t))==32;tx=t;assert z['s'].tolist()==[2048,4096,6144]
    D[p]=z['dam'][o,0][:,:,0];assert np.isfinite(D[p]).all();print(f'{p:7s} KL x 1000: mean {1e3*D[p].mean():6.1f}  by s',' '.join('%.1f'%(1e3*x) for x in D[p].mean(0)),' median text %.1f  worst text %.1f'%(1e3*np.median(D[p].mean(1)),1e3*D[p].mean(1).max()))
def r(a,b):
    if a not in D or b not in D: return None
    x,y=D[a].mean(1),D[b].mean(1);q=np.percentile((W@x)/(W@y),(2.5,97.5));print(f'  {a} / {b}  {x.mean()/y.mean():.2f} [{q[0]:.2f}, {q[1]:.2f}]  texts where the first is better {(x<y).sum()} of 32');return x.mean()/y.mean(),q[1]
for a,b in(('H7','G7'),('I7','G7'),('H7','I7'),('H7g','G7'),('H7g','H7'),('H7','HX1017'),('H7g','HX1017'),('G7','HX1017'),('H7','A2'),('H8','G8'),('H8g','G8'),('H8g','H8'),('H8','U4S'),('H8g','U4S'),('G8','U4S')): r(a,b)
if all(p in D for p in N):
    ok=lambda a,b:(lambda v:v[0]<=.8 and v[1]<1)(r(a,b));u=ok('H7','G7') and ok('H8','G8');g=ok('H7g','G7') and ok('H8g','G8');print('FROZEN:','OUR SCORE MAKES BETTER PLANS (unguarded)' if u else 'ONLY WITH THE GUARD: G7g and G8g are owed before the score gets the credit' if g else 'NOT SHOWN AT BOTH BUDGETS')
