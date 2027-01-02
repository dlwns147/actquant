"""read436.py (host): FROZEN before output (step 436, round i55). Answers on file with nothing lowered, four draws (step 429): every write W1 66.0, once in 9 W9 62.9, rolling R1 50.0; KL and read error order them the other way (W9 < R1 < W1)
PRIMARY  D(4096), per head through norm, gate and out_proj, summed over 768 heads, pooled over texts (sum over sum), 24 texts resampled, 95 %
 PASS    W9 / W1 > 1 with its lower end > 1, AND R1 / W1 > W9 / W1 with the lower end of R1 / W9 > 1: the cause orders all three as the answers do -> the causal test in answers (W1's error held for 9 tokens)
 DEAD    upper end of W9 / W1 < 1.1, or of R1 / W1 < 1: time coherence of the read error is not the cause
 else OPEN
BESIDE   L = 1, 9, 64, 512; heads of a layer added before squaring; puzzles / maths; the slow tenth is not singled out; H / W1 at L = 1 must lie within .8 to 1.25 (held error has W1's size) or the causal arm needs another form
Forecast, lead: W9 / W1 at 4,096 BELOW 1 (size ratio about .2, and every-write errors of slow heads last long too): DEAD 65 %. Claude: about 3.3"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';Q=[np.load(D+f'rq436_{i}.jsonl.sg436.npz') for i in range(4)];c=lambda k:np.concatenate([q[k] for q in Q]);dh,dl,raw,sg,rid=c('dh').sum(-1),c('dl').sum(-1),c('raw').sum(-1),c('sg').sum(-1),c('rids');n=len(rid);W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);A=['W1','R1','W9','H'];assert n==24
def ra(x,y,w=W): b=(w@x)/(w@y);return x.sum()/y.sum(),*np.percentile(b,[2.5,97.5])
s=lambda t:'%.3f [%.3f, %.3f]'%t
print('read error / signal, squared',dict(zip(A,(raw.sum(0)/sg.sum()).round(6).tolist())))
for nm,d in(('heads apart',dh),('layer output',dl)):
    for i,L in enumerate((1,9,64,512,4096)): print(nm,'L',L,'| R1 / W1',s(ra(d[:,i,1],d[:,i,0])),'| W9 / W1',s(ra(d[:,i,2],d[:,i,0])),'| R1 / W9',s(ra(d[:,i,1],d[:,i,2])),'| H / W1',s(ra(d[:,i,3],d[:,i,0])),'| growth over independent, W1 R1 W9 H',((d[:,i]/c('cnt')[:,[i]]).sum(0)/(d[:,0]/c('cnt')[:,[0]]).sum(0)).round(1).tolist())
a,b,r=ra(dh[:,4,2],dh[:,4,0]),ra(dh[:,4,1],dh[:,4,0]),ra(dh[:,4,1],dh[:,4,2]);print('VERDICT','PASS' if a[1]>1 and r[1]>1 else 'DEAD' if a[2]<1.1 or b[2]<1 else 'OPEN')
