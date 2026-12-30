"""read300a.py: state prices under FILL, 32 texts (step 300 a): the frozen validity check, then ../fill_price.npz (st [768, 5], kv [64, 2] = increments 4 > 3, 3 > 2 as sched179.prices)"""
import sys;sys.argv=['x','d'];import numpy as np,glob,sched179 as S;from scipy.stats import spearmanr as r
Z=[np.load(f) for f in sorted(glob.glob(S.O+'p300_*-*.npz'))];g=lambda k:np.concatenate([z[k] for z in Z]);rid=g('rids');assert len(set(rid))==32==len(rid),len(rid)
x,_=S.load(S.O+'p179h_k1');xs,xk=map(np.asarray,S.prices(x,np.arange(32)));xs=xs*1e3;I,S1=g('st_dr_I'),g('st_dr_S1')
def pr(t): f=np.maximum(I[t].mean((0,1)),(S1[t]**2).mean((0,1)))/2/2048*1e3;f=f-f[:,4:];return np.maximum(np.maximum.accumulate(f[:,::-1],1)[:,::-1],0),np.maximum(I[t].mean((0,1)),(S1[t]**2).mean((0,1)))[:,4].sum()/2/2048*1e3
st,fl=pr(np.arange(32));m=[158.88,12.92,4.66,.67];p=st.sum(0)[:4]+fl
print('all heads at 2 3 4 6 bit, m nats: price fill',p.round(2),'measured',m,'ratio',(p/m).round(2));print('old price under each',(xs.sum(0)[:4]).round(2),'measured [236.89 49.15 75.13 2.75]')
k=lambda a:np.maximum(g('kv_dr_I')[a].mean((0,1)),(g('kv_dr_S1')[a]**2).mean((0,1)))/2/2048;kk=k(np.arange(32));c=r(kk[:,0],xk[:,0])[0];c2=r(kk[:,1],xk.sum(1))[0];print('KV rank against p179h_k1: to 3 bit %.3f, to 2 bit %.3f; size %.2f %.2f'%(c,c2,kk[:,0].sum()/xk[:,0].sum(),kk[:,1].sum()/xk.sum()))
raw=(np.maximum(I.mean((0,1)),(S1**2).mean((0,1)))/2/2048*1e3);w=raw.sum(0);print('RAW sums, no monotone clean-up (p150)',w.round(2),'| heads with a reversal',{a:int((raw[:,i]<raw[:,i+1]).sum()) for i,a in enumerate(('2<3','3<4','4<6','6<8'))},'share of the 4 bit price in heads with 3<4: %.2f'%(raw[raw[:,1]<raw[:,2],2].sum()/raw[:,2].sum()));ok=c>=.99 and w[0]>w[1]>w[2]>w[3]>w[4];print('VALID' if ok else 'NOT VALID')
a,b=pr(np.arange(0,32,2))[0],pr(np.arange(1,32,2))[0];print('halves of the texts, rank a width',[round(r(a[:,i],b[:,i])[0],3) for i in range(4)],'| fill against old',[round(r(st[:,i],xs[:,i])[0],3) for i in range(4)])
if ok: np.savez(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/../fill_price.npz',st=st/1e3,kv=xk)
