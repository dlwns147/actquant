"""room76.py (host; owed 76, before round i38 is decided; free): how often does the WHOLLY UNCOMPRESSED original (16-bit weights, vLLM, old prompt form: no W4 row exists) end inside the .50 wall of our main cells, on a draw that did NOT choose the item? Our items were chosen by the mean of the original's two lengths, so those two flatter it.
(1) direct: pool items whose ONE run lies in the class band, read on the OTHER run; by task, weighted to our cell's mix; 95 % by items
(2) model: log length = item + noise, normal, by task (pool); predictive share for our 200 items given both their lengths
Beside: our arms' share ended inside the same wall"""
import json,glob,numpy as np
from math import erf,sqrt,log
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';P=D+'E-0194/panel140/';JL=lambda f:[json.loads(l) for l in open(f)];g=np.random.default_rng(0);INF=10**7
L={};
for x in JL(P+'onfile140.jsonl'): L[x['group']]=(x['task'],[x['len1'] if x['len1']<x['cap'] else INF,x['len2'] if x['len2']<x['cap'] else INF],x['cap'])
t={x['group']:x['task'] for x in JL(P+'pool140.jsonl')};r={}
for f in sorted(glob.glob(P+'ref_*.jsonl')):
    for x in JL(f): r.setdefault(x['group'],{})[x['run']]=len(x['gen']) if x['stopped'] else INF
n0=len(L)
for k,v in r.items():
    if len(v)==2: L[k]=(t[k],[v[1],v[2]],24576)
print('items with two lengths',len(L),'on file',n0)
ph=lambda z:.5*(1+erf(z/sqrt(2)))
for c,n,arms in(('r50','4K',('Og','Ov','Ol','Ot','O5')),('u50','8K',('Og','Ov','Ol','Ot','Oc')),('v50','16K',('Og','Ov','Oc'))):
    R=json.load(open(D+f'E-0191/specs/q179{c}Og0.json'))['rows'];m=[y['meta'] for y in R];S={a:json.load(open(D+f'E-0194/b/results/side_q179{c}{a}.json'))['rows'] for a in arms};lo,hi=min(x['len0'] for x in m),max(x['len0'] for x in m);W=np.median([x['n'] for x in S['Og'].values() if x['full']]);mix={k:np.mean([x['task']==k for x in m]) for k in('math','zebra')}
    est=0;bs=np.zeros(4000);pr=0;txt=[]
    for k in mix:
        q=[(a,b) for T,(a,b),cap in L.values() if T==k for a,b in((a,b),) if cap>=min(16384,1.01*W) and (cap>W)];it=[[float(b<=W) for a,b in((a,b),(b,a)) if lo<=a<=hi] for a,b in q];it=[i for i in it if i];s=np.array([sum(i) for i in it]);w=np.array([len(i) for i in it]);e=s.sum()/w.sum();I=g.integers(len(it),size=(4000,len(it)));est+=mix[k]*e;bs+=mix[k]*s[I].sum(1)/w[I].sum(1)
        z=np.log(np.array([(a,b) for a,b in q if a<INF and b<INF]));sw=np.sqrt(((z[:,0]-z[:,1])**2).mean()/2);mu=z.mean();sb=np.sqrt(max(z.mean(1).var()-sw**2/2,1e-6));V=1/(1/sb**2+2/sw**2)
        o=[ph((log(W)-V*(mu/sb**2+(log(x['len1'])+log(x['len2']))/sw**2))/sqrt(V+sw**2)) for x in m if x['task']==k];pr+=mix[k]*np.mean(o);txt.append('%s: band items %d, other run inside %.3f, model %.3f (sd item %.2f, draw %.2f)'%(k,len(it),e,np.mean(o),sb,sw))
    print(n,'wall',int(W),'| original on a fresh draw: direct %.3f [%.3f, %.3f], model %.3f'%(est,*np.percentile(bs,(2.5,97.5)),pr),'| its two choosing draws %.3f'%np.mean([x[l]<=W for x in m for l in('len1','len2')]),'| ours ended inside:',{a:round(float(np.mean([bool(x['stopped']) and x['n']<=W for x in S[a].values()])),3) for a in arms});print('   ','; '.join(txt))
