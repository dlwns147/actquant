import numpy as np, torch, json
COL={2:5,3:1,4:2,6:3,8:4}; COLQ={2:0,3:1,4:2,6:3,8:4}
miss={'HX1017':.87598,'R6':.88574,'R5':.89258,'d':.90332,'R7':.90625,'c':.90918,'SHAM':.91211,'DB7':.91406,'RS':.91895,'R1':.92383,'R2':.92480,'R4':.92578,'b':.92676,'R3':.94141,'a':.94531,'G7':.95312}
def bits(f): d=torch.load(f,map_location='cpu',weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
B={p:bits(f'/SSD/actquant_rloop/E-0172/plans/{p}.pt') for p in miss}
c3=np.load('/SSD/actquant_rloop/E-0179/agg3/cost3.npz'); c2=np.load('/SSD/actquant_rloop/E-0179/agg2/cost2.npz')
def rk(x): return np.argsort(np.argsort(x)).astype(float)
def score(vals,names):
    y=np.array([miss[p] for p in names]); x=np.array([vals[p] for p in names]); rho=np.corrcoef(rk(x),rk(y))[0,1]; ok=tot=0
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            dy=y[i]-y[j]
            if abs(dy)<0.02: continue
            tot+=1; ok+=np.sign(x[i]-x[j])==np.sign(dy)
    return round(rho,3),f'{ok}/{tot}'
def ps(T,b,cols): idx=np.array([cols.get(x,-1) for x in b]); m=idx>=0; return float(T[np.arange(768)[m],idx[m]].sum())
print('c2 keys',c2.files[:6])
for name,T in [('C5 label-grad (Eq.8-type, template, W4)',c3['c5']),('CF Fisher/JSD (template, W4)',c3['cF']),('C2 (ref)',c2['c2'])]:
    for cn,cols in [('nearest',COL),('quad',COLQ)]:
        v={p:ps(T,B[p],cols) for p in miss}
        print(name,cn,'all',score(v,list(miss)),'noG7',score(v,[p for p in miss if p!='G7']))
