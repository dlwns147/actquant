import numpy as np, torch, json
# width axis in raw: 2q,3,4,6,8,2n ; plan widths -> column (2 priced as nearest = col 5)
COL={2:5,3:1,4:2,6:3,8:4}; COLQ={2:0,3:1,4:2,6:3,8:4}
miss={'HX1017':.87598,'R6':.88574,'R5':.89258,'d':.90332,'R7':.90625,'c':.90918,'SHAM':.91211,'DB7':.91406,'RS':.91895,'R1':.92383,'R2':.92480,'R4':.92578,'b':.92676,'R3':.94141,'a':.94531,'G7':.95312}
def bits(f): d=torch.load(f,map_location='cpu',weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
B={p:bits(f'/SSD/actquant_rloop/E-0172/plans/{p}.pt') for p in miss}
raw=[np.load(f'/SSD/actquant_rloop/E-0179/agg2/raw_t{k}.npz') for k in range(12)]
def sel_all(z): return np.ones(len(z['tpos']),bool)
def sel_bd(z): return z['feat_boundary']>0
def sel_top(z): pc=z['feat_p_close']; return pc>=np.quantile(pc,0.99)
def sel_late(z): return z['feat_tfrac']>0.5
def table(key,sel):  # mean over selected reads of proj^2 -> [768,6]
    s=np.zeros((24,6,32)); n=0
    for z in raw:
        m=sel(z); P=z[key][:,m].astype(np.float64); s+= (P if key=='err' else P**2).sum(1); n+=m.sum()
    return s.transpose(0,2,1).reshape(768,6)/max(n,1), n
def plan_sum(T,b,cols):
    idx=np.array([cols.get(x,-1) for x in b]); m=idx>=0; return float(T[np.arange(768)[m],idx[m]].sum())
def onesided(b):
    # per read: s_t = sum_h -proj2 (signed suppression of log p_close); J = [mean_t s_t]_+^2 + mean_t [(s_t - mean)_+]^2
    vals=[]
    idx=np.array([COL.get(x,-1) for x in b]); m=idx>=0; L=np.arange(768)[m]//32; H=np.arange(768)[m]%32; W=idx[m]
    for z in raw:
        P=z['proj2'].astype(np.float64)   # [24,R,6,32]
        vals.append(-(P[L,:,W,H].sum(0)))  # [R]
    s=np.concatenate(vals); mu=s.mean(); return max(mu,0)**2+np.mean(np.clip(s-mu,0,None)**2)
V={}
T,n=table('proj2',sel_all); V['V0 C2-quad']=(T,COLQ,n); V['V1 C2-nearest']=(T,COL,n)
T,n=table('proj3',sel_all); V['V2 C3 repeat']=(T,COL,n)
T,n=table('proj4',sel_all); V['V3 C4 pivot']=(T,COL,n)
T,n=table('proj2',sel_bd); V['V4 C2 boundary']=(T,COL,n)
T,n=table('proj2',sel_top); V['V5 C2 top1% p_close']=(T,COL,n)
T,n=table('proj2',sel_late); V['V6 C2 late']=(T,COL,n)
T,n=table('err',sel_all); V['V8 flat readout err (no grad)']=(T,COL,n)
C7=np.load('/SSD/actquant_rloop/E-0128/p52/calib152.npz')['cost'].astype(float); V['Eq8']=(C7[:,:5],COLQ,0)
def rk(x): return np.argsort(np.argsort(x)).astype(float)
def score(vals,names):
    y=np.array([miss[p] for p in names]); x=np.array([vals[p] for p in names]); rho=np.corrcoef(rk(x),rk(y))[0,1]
    ok=tot=0
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            dy=y[i]-y[j]
            if abs(dy)<0.02: continue
            tot+=1; ok+=np.sign(x[i]-x[j])==np.sign(dy)
    return rho,ok,tot
out={}
for k,(T,cols,n) in [(k,v) for k,v in V.items() if k.startswith('V8')]:
    vals={p:(onesided(B[p]) if T is None else plan_sum(T,B[p],cols)) for p in miss}
    a=score(vals,list(miss)); b=score(vals,[p for p in miss if p!='G7'])
    out[k]=dict(n_reads=None if n is None else int(n),rho=round(a[0],3),pairs=f'{a[1]}/{a[2]}',rho_noG7=round(b[0],3),pairs_noG7=f'{b[1]}/{b[2]}')
    print(k,out[k],flush=True)
json.dump(out,open('/SSD/actquant_rloop/E-0179/agg2/gate2b.json','w'),indent=1)
