"""sets164.py (host): the fork rows of step 164 as SETS of units -> sets164.json, from rank164.json (run rank164.py first; after p164h: rank164.py --final, then this again: the head sets appear and the layer order is the own codec's)
WHY SETS: on f161's fit texts every row that changes anything carries a floor of about 1.6 to 2 nats over 2,048 tokens, paid ONCE (pairs: measured = sum - floor within 2 %), while one KV head's cut is priced at .01 to .1 nats: single units would measure the floor. A set of 16 units is priced at .3 to 4 nats
 layer  one role, one width: 4 of the 8 layers (all 4 heads) against the other 4. split a = cheap four / dear four; split b = ranks 1 2 5 6 / 3 4 7 8. Text number k of a role and time takes split a (k even) or b (k odd), both roles, widths 3 and 2 = 8 rows
 head   one role, one width: in every layer the 2 cheap heads / the 2 dear heads = 8 rows
 state  A = few dear heads, B = many heads of middle price, SAME sum of price: the plain sum says equal damage, the sum of square roots says B = `root` times A (2 rows)
        C = the 450 heads that are cheapest per byte: the only heads the price lowers BEFORE a KV cut, so the only row where it can differ from 'state last' (A and B are dearer per byte than every KV row, by either rule)"""
import os,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));z=json.load(open(HERE+'/rank164.json'));fr={int(k):v for k,v in json.load(open(HERE+'/halves164.json'))['freed'].items()};o=dict(source=z['source'],layer={},head={});n=lambda r,l,h:f'{r}{l}.{h}'
for q,r in enumerate('KV'):
    v=np.array(z['kv'])[32*q:32*q+32].reshape(8,4);d=np.argsort(v.sum(1),kind='stable');S=lambda i:[n(r,int(d[j]),h) for j in sorted(i) for h in range(4)];p=lambda i:float(v[d[list(i)]].sum())
    for s,a,b in(('a',(0,1,2,3),(4,5,6,7)),('b',(0,1,4,5),(2,3,6,7))): o['layer'][r+s]=dict(cheap=S(a),dear=S(b),forecast=p(b)/p(a))
    if z['source']=='p164h': e=np.argsort(v,1,kind='stable');o['head'][r+'h']={k:[n(r,l,int(h)) for l in range(8) for h in e[l,c]] for k,c in(('cheap',slice(0,2)),('dear',slice(2,4)))}|dict(forecast=float(np.take_along_axis(v,e,1)[:,2:].sum()/np.take_along_axis(v,e,1)[:,:2].sum()))
I=np.array([0 if x is None else x*fr[i] for i,x in enumerate(z['state'])]);r=np.argsort(-I);A=[];t=4.
while I[A].sum()<t: A.append(int(r[len(A)]))
m=[int(x) for x in r if .02<I[x]<.06 and int(x) not in A];g=np.random.default_rng(164);g.shuffle(m);B=[]
while I[B].sum()<I[A].sum() and m: B.append(m.pop())
C=[int(x) for x in np.argsort([np.inf if x is None else x for x in z['state']],kind='stable')[:450]];assert not set(C)&set(A)
o['state']=dict(A=sorted(A),B=sorted(B),C=sorted(C),priceC=float(I[C].sum()),bytesC=sum(fr[x] for x in C),price=[float(I[A].sum()),float(I[B].sum())],root=float(np.sqrt(I[B]).sum()/np.sqrt(I[A]).sum()),bytes=[sum(fr[x] for x in A),sum(fr[x] for x in B)])
json.dump(o,open(HERE+'/sets164.json','w'));print({k:round(v['forecast'],2) for k,v in o['layer'].items()},{k:round(v['forecast'],2) for k,v in o['head'].items()},len(A),len(B),o['state']['price'],'root ratio',round(o['state']['root'],2),'bytes',o['state']['bytes'])
