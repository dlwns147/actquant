"""rank164.py [--final] (host, numpy): first ranking of single units for the choice of fork rows -> rank164.json. Number = 1/2 I = KL in nats over the 2,048 tokens after the cut (second order, see price164.py), mean of 32 texts, two label draws, s = 4,096, per byte freed at s
  kv     order of units164.json (K0.0 .. K7.3, V0.0 .. V7.3), cut 4 > 2; kv3 = 4 > 3; kv23 = 3 > 2. Source now: step 103 (older codec, by LAYER: its four heads get the same number); --final: p164h (own codec, by head)
  state  768 heads at A2's last width, null at width 8"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);import as161
F=as161.load('forks158');U=F.units();O=F.D+'E-0191/out/f/';P=('0-8','8-16','16-24','24-32');fin='--final' in sys.argv
def get(n,k):
    A=[np.concatenate([np.load(O+f'{n}_s{s}_{p}.npz')[k][:,1] for p in P]) for s in((0,1) if not fin else (0,)) if os.path.exists(O+f'{n}_s{s}_0-8.npz')];return sum(A)/len(A)
w=np.array(U['width']);f=np.array([F.cost(8)-F.cost(int(v)) for v in w]);I=get('p164h' if fin else 'p103_KIVI','st_I').sum(-1).mean(0).reshape(768,5)[np.arange(768),[{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w]]/2
K=get('p164h' if fin else 'p103_KIVI','kv_I').sum(-1).mean(0)/2;K=K if fin else np.repeat(K[:,:,None]/4,4,2);K=K.transpose(1,0,2,3).reshape(64,5);nb=F.blk(4224);B=dict(kv=np.repeat([7936.,8192.],32),kv3=np.full(64,4096.),kv23=np.repeat([3840.,4096.],32))
o={k:(K[:,c]/(B[k]*nb)).tolist() for k,c in(('kv',2),('kv3',1),('kv23',0))};o['state']=[None if b==0 else float(a/b) for a,b in zip(I,f)];o['source']='p164h' if fin else 'p103 KIVI by layer';json.dump(o,open(os.path.join(HERE,'rank164.json'),'w'))
for r,x in(('K',K[:32]),('V',K[32:])):
    for c,n in((1,'4>3'),(0,'3>2')): print(r,n,'nats over 2,048 tokens by layer (4 heads):',x[:,c].reshape(8,4).sum(1).round(3).tolist())
print('state heads: number, quantiles of nats a head (10, 50, 90, 99 %), sum',(f>0).sum(),np.percentile(I[f>0],(10,50,90,99)).round(4).tolist(),I[f>0].sum().round(1),'; share of the dearest 50 heads',(np.sort(I[f>0])[-50:].sum()/I[f>0].sum()).round(3))
