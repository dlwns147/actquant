"""mk194t2.py: step 60. What of the 17 heads (layers 16-23, HX1017 wider than DB7, mk194s.py) does 2 bits destroy: the OLD CONTENT or the strength of the writes? Exact state + parts of the measured mean law of DB7 (DB7_lin, uncompensated), rows of step 58, no rounding noise: T0 exact; TA loss of old content (a) in the 17 only; TW weak writes (b, c) in the 17 only; TD a of all DB7 heads; TX a of all DB7 heads but the 17. -> out/coef/{T0..}_lin.npz, specs/ansT_{0,1}.json. Host"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=D+'E-0191/out/coef/';H=[tuple(x) for x in json.load(open(D+'E-0194/h17.json'))];assert len(H)==17;q=np.load(C+'DB7_lin.npz');m=np.zeros((24,32),bool)
for l,h in H: m[l,h]=1
Z=np.zeros((24,32),np.float32);p={x:q[x].reshape(24,32).astype(np.float32) for x in 'abc'};A=dict(T0=(Z,Z,Z),TA=(p['a']*m,Z,Z),TW=(Z,p['b']*m,p['c']*m),TD=(p['a'],Z,Z),TX=(p['a']*~m,Z,Z))
h_=np.load(C+'HX1017_lin.npz');h={x:h_[x].reshape(24,32).astype(np.float32) for x in 'abc'};A.update(TH=(np.where(m,h['a'],p['a']),Z,Z),TV=(Z,h['b']*m,h['c']*m))   # step 60b
for n,(a,b,c) in A.items(): np.savez(C+n+'_lin.npz',a=a,b=b,c=c);print(n,'sum a %.3f b %.2f c %.2f'%(a.sum(),b.sum(),c.sum()))
print('a of the 17',p['a'][m].round(4).tolist(),'b',p['b'][m].round(2).tolist());R=json.load(open(D+'E-0191/specs/ansR_DB.json'));G=sorted({r['group'] for r in R['rows']})
for i in(0,1): g=set(G[i::2]);r=[dict(x,sched=[[1,['stopq@'+','.join(map(str,range(24)))]]]) for x in R['rows'] if x['group'] in g];json.dump(dict(plan='HX1017',rows=r),open(D+f'E-0191/specs/ansT_{i}.json','w'));print(i,len(r),R['plan'])
