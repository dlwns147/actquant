"""E-0136 p2 step 1: compare A1 (calib118 Eq.8 per-head cost, summed to 96 groups) vs A2 (measured unit JSD cost, 96 groups) per width. Run in container (CPU)."""
import json, numpy as np, torch
def spearmanr(a,b):
    a=np.asarray(a);b=np.asarray(b);ra=a.argsort().argsort();rb=b.argsort().argsort();return (np.corrcoef(ra,rb)[0,1],)
X='/SSD/actquant_rloop/E-0136'; W=[2,4,6,8,16]
C=torch.load('/SSD/actquant_rloop/E-0118/calib118.pt',map_location='cpu',weights_only=False)
cw=[int(x) for x in C['widths']]; c=C['cost'].numpy().astype(float)
a1=np.stack([c[:,cw.index(w)].reshape(96,8).sum(1) for w in W],1)   # head order layer-major, 32 heads/layer, octets
fl=json.load(open(f'{X}/cells/plans/FLOOR_s128.json'))['win']['all']
raw=np.zeros((96,5)); se=np.zeros((96,5)); neg=[]
for g in range(96):
    for j,w in enumerate(W):
        u=json.load(open(f'{X}/cells/units/u{g}_{w}_s128.json'))['win']['all']
        d=np.array(u['per_item'])-np.array(fl['per_item']); raw[g,j]=d.mean(); se[g,j]=d.std(ddof=1)/np.sqrt(len(d))
print('A1 calib shape',c.shape,'widths',cw)
print('width | spearman(A1,A2raw) | spearman(A1,A2raw/ only |A2|>2SE) | frac |A2|<2SE | median SE | A1 total | A2 total(raw sum) | mean ratio A2/A1')
for j,w in enumerate(W):
    m=np.abs(raw[:,j])>2*se[:,j]
    r=spearmanr(a1[:,j],raw[:,j])[0]; r2=spearmanr(a1[m,j],raw[m,j])[0] if m.sum()>4 else float('nan')
    print(w,round(r,3),round(r2,3),round(1-m.mean(),2),f'{np.median(se[:,j]):.2e}',f'{a1[:,j].sum():.3e}',f'{raw[:,j].sum():.3e}',f'{raw[:,j].sum()/a1[:,j].sum():.3e}')
# per-layer aggregate
L1=a1.reshape(24,4,5).sum(1); L2=raw.reshape(24,4,5).sum(1)
print('layer-level spearman by width',[round(spearmanr(L1[:,j],L2[:,j])[0],3) for j in range(5)])
# disagreements at 4 bit and 2 bit: rank diff
for j in (0,1):
    r1=a1[:,j].argsort().argsort();r2=raw[:,j].argsort().argsort(); dd=r2-r1
    top=np.argsort(-np.abs(dd))[:8]; print('width',W[j],'biggest rank gaps (group,layer,octet,rankA1,rankA2,A2raw,SE):',[(int(g),int(g//4),int(g%4),int(r1[g]),int(r2[g]),f'{raw[g,j]:.1e}',f'{se[g,j]:.1e}') for g in top])
# plan-level: A1 plan 9MB sum of A2-measured cost vs A2 plan
p=json.load(open(f'{X}/plans/plans136_A2.json')); print('A2 plan hist',{k:v['hist'] for k,v in p.items()})
P=json.load(open('/SSD/actquant_rloop/E-0136/cells/plans/A1_9_s128.json'))['win']['all']['mean']
print('measured A1_9 excess',P-fl['mean'])
# A1 plan group widths -> additive A2 prediction
try:
    d=torch.load('/SSD/actquant_rloop/E-0118/plans/plan_S9.pt',map_location='cpu',weights_only=False); bits=torch.cat([v[0] for v in d['plan'].values()]).numpy()
except Exception as e: print('no plan_S9',e); bits=None
if bits is not None:
    pred=0; mixed=0
    for g in range(96):
        b=bits[g*8:(g+1)*8]
        for w in b:
            if w in W: pred+=max(raw[g,W.index(w)],0)/8
    print('A2 raw additive prediction for A1 S-9 plan (head-fraction share):',pred,' heads of A1 by width',{int(w):int((bits==w).sum()) for w in np.unique(bits)})
    print('A1 plan: groups with mixed widths',sum(len(set(bits[g*8:(g+1)*8]))>1 for g in range(96)),'of 96')
