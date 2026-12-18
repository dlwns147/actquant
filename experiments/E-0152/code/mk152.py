"""E-0152 p1 steps 1-2: base plan (screened clean-s0 Eq.8 plan, = E-0146 plan_A) + 24 equal-byte exchanges + frozen forecasts. CPU only."""
import sys, json, numpy as np, torch
D=128; WID=[2,3,4,6,8,16,32]; MENU=[2,3,4,6,8]
hb=lambda b: 4*D*D if b==32 else 2*D*D if b==16 else b*D*D//8+2*D+(2*D*D//32 if b==2 else 2*D)
A=np.load('/SSD/actquant_rloop/E-0146/plans/bits_A.npy')
FL=[(19,14),(19,15),(22,16),(22,17)]; fl={l*32+h for l,h in FL}
c2=np.load('/SSD/actquant_rloop/E-0138/p2_E_h2048.pt'.replace('.pt','.pt'),allow_pickle=True) if False else None
E=torch.load('/SSD/actquant_rloop/E-0138/p2_E_h2048.pt',weights_only=False,map_location='cpu')['cost'].numpy().astype(float)
F=torch.load('/SSD/actquant_rloop/E-0138/p2_F4_h4096.pt',weights_only=False,map_location='cpu')['cost'].numpy().astype(float)
C=np.load('/SSD/actquant_rloop/work/rloop/experiments/E-0144/results/costs.npz')['clean_s0'].astype(float)
ci=lambda T,k,w: T[k,WID.index(w)]
rng=np.random.default_rng(152)
STEPS=[(2,3),(3,4),(4,6)]
def delta(T,i,j,lo,hi): return (ci(T,i,hi)-ci(T,i,lo))+(ci(T,j,lo)-ci(T,j,hi))   # i up lo->hi, j down hi->lo
cand=[]
for lo,hi in STEPS:
    I=[k for k in range(768) if A[k]==lo]; J=[k for k in range(768) if A[k]==hi]
    for i in I:
        for j in J:
            if j in fl and lo<4: continue            # screen: flagged heads stay >=4
            cand.append(dict(i=i,j=j,lo=lo,hi=hi,d2=delta(E,i,j,lo,hi),d4=delta(F,i,j,lo,hi),dc=delta(C,i,j,lo,hi),
                 rel=abs(delta(E,i,j,lo,hi))/(abs(ci(E,i,hi)-ci(E,i,lo))+abs(ci(E,j,lo)-ci(E,j,hi))+1e-30)))
print(len(cand),'candidates')
used=set(); chosen=[]
def ok(c): return c['i'] not in used and c['j'] not in used and c['i']!=c['j']
def take(c,grp):
    used.update([c['i'],c['j']]); chosen.append(dict(c,group=grp))
def pick(pool,n,grp,steps_q):
    for st,q in zip(STEPS,steps_q):
        P=[c for c in pool if (c['lo'],c['hi'])==st and ok(c)]; rng.shuffle(P); got=0; lays=set()
        for c in P:
            if got>=q: break
            if not ok(c) or (c['i']//32 in lays): continue
            take(c,grp); lays.add(c['i']//32); got+=1
# growth-head exchanges first (flagged head at 4 goes up 4->6): one large-gap, one small-gap
g=[c for c in cand if (c['lo'],c['hi'])==(4,6) and c['i'] in fl]
big=np.quantile([abs(c['d2']) for c in cand],0.9); sm=np.quantile([c['rel'] for c in cand],0.05)
G1=[c for c in g if abs(c['d2'])>=np.quantile([abs(x['d2']) for x in g],0.75)]; G2=[c for c in g if c['rel']<=0.1]
print('growth cands',len(g),len(G1),len(G2))
nfirst=0
QS={st:np.quantile([abs(x['d2']) for x in cand if (x['lo'],x['hi'])==st],0.9) for st in STEPS}
L=[c for c in cand if abs(c['d2'])>=QS[(c['lo'],c['hi'])]]
S=[c for c in cand if c['rel']<=0.05]
O=[c for c in cand if np.sign(c['d2'])!=np.sign(c['d4']) and c['rel']>=0.05]
print(len(L),len(S),len(O))
if G1: c=G1[rng.integers(len(G1))]; take(c,'large')
if G2:
    G2=[c for c in G2 if ok(c)]
    if G2: c=G2[rng.integers(len(G2))]; take(c,'small')
def top(grp,pool,n,q):
    have=sum(1 for c in chosen if c['group']==grp)
    # quota per step, minus those already taken
    qq=[q[k]-sum(1 for c in chosen if c['group']==grp and (c['lo'],c['hi'])==STEPS[k]) for k in range(3)]
    pick(pool,n,grp,[max(0,x) for x in qq])
top('large',L,8,[3,3,2]); top('small',S,8,[3,3,2]); top('opposite',O,8,[3,3,2])
for grp in ('large','small','opposite'):
    n=sum(1 for c in chosen if c['group']==grp); print(grp,n)
assert len(chosen)==24,len(chosen)
B=A.copy()
ex=[]
for n,c in enumerate(chosen):
    b=A.copy(); b[c['i']]=c['hi']; b[c['j']]=c['lo']
    assert sum(hb(int(x)) for x in b)==sum(hb(int(x)) for x in A)
    ex.append(dict(id=n,group=c['group'],step=f"{c['lo']}<->{c['hi']}",up=dict(layer=int(c['i']//32),head=int(c['i']%32),w_from=c['lo'],w_to=c['hi']),
        down=dict(layer=int(c['j']//32),head=int(c['j']%32),w_from=c['hi'],w_to=c['lo']),growth_head=bool(c['i'] in fl or c['j'] in fl),
        eq8_2K_dcost=c['d2'],eq8_4K_dcost=c['d4'],eq8_clean_s0_dcost=c['dc'],pred_sign_2K=int(np.sign(c['d2'])),pred_sign_4K=int(np.sign(c['d4'])),
        measured_unit_JSD_dcost=None,measured_note="E-0128/E-0139 measured unit-JSD table (costs76_L0_5 'mean') covers only 2-bit heads of layers 0-5; no exchange is covered"))
    np.save(f'/SSD/actquant_rloop/E-0152/plans/bits_x{n:02d}.npy',b)
np.save('/SSD/actquant_rloop/E-0152/plans/bits_base.npy',A)
json.dump(dict(base='E-0146 plan_A (screened clean-s0 Eq.8, 6,998,368 B)',flagged=FL,
  forecast_rule="exchange = head up one step (lo->hi), other head down (hi->lo); predicted dcost = cost(B)-cost(base) (negative => B better); 2K = E-0138 p2_E_h2048 cost, 4K = E-0138 p2_F4_h4096 cost",exchanges=ex),open('results/forecasts.json','w'),indent=1)
print(sum(e['pred_sign_2K']!=e['pred_sign_4K'] for e in ex),'opposite-sign;',sum(e['growth_head'] for e in ex),'with growth head')
