"""read219.py CONTS (host): step 219 by the frozen rule of mk219.py; arms on file; points and log odds"""
import json,sys,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';d=json.load(open(B+'side_219.json'));C=sys.argv[1];rg=np.random.default_rng(219);A=[a for a in('hR','hA','hB','hC','hD','hE') if any(k.startswith(a+C[-1]) for k in d)]
G={}
for t in('math','zebra'):
    I=sorted({k.split('|')[1] for k,v in d.items() if v['task']==t});assert len(I)==100;J=rg.integers(0,100,(10000,100))
    for a in A:
        for f in('right','stopped'): v=np.array([np.mean([float(d[f'{a}{s}|{i}'][f]) for s in C]) for i in I]);G[t,a,f]=(v.mean(),v[J].mean(1))
q=lambda b:'[%.1f, %.1f]'%tuple(100*np.percentile(b,[2.5,97.5]));D=lambda t,a,f='right':(G[t,a,f][0]-G[t,'hR',f][0],G[t,a,f][1]-G[t,'hR',f][1]);lo=lambda p:np.log((p*200+.5)/(200.5-p*200))
for t in('math','zebra'):
    for a in A: p,b=D(t,a);e,c=D(t,a,'stopped');print(t,a,'right %.1f ended %.1f'%(100*G[t,a,'right'][0],100*G[t,a,'stopped'][0]),'| d right %+.1f %s ended %+.1f %s | log odds %+.2f'%(100*p,q(b),100*e,q(c),lo(G[t,a,'right'][0])-lo(G[t,'hR','right'][0])))
print();win=[];any3=False
for a in A[1:]:
    p=(D('math',a)[0]+D('zebra',a)[0])/2;b=(D('math',a)[1]+D('zebra',a)[1])/2;print('B',a,'%+.1f'%(100*p),q(b));ok=a!='hE' and round(p,6)>.03 and D('zebra',a)[0]>=0;any3|=ok;win+=[a]*int(bool(ok and np.percentile(b,2.5)>0))
if 'hD' in A:
    p=D('zebra','hA')[0]+D('zebra','hB')[0]-D('zebra','hC')[0]-D('zebra','hD')[0];b=D('zebra','hA')[1]+D('zebra','hB')[1]-D('zebra','hC')[1]-D('zebra','hD')[1]
    print('puzzles fast half - slow half %+.1f'%(100*p),q(b),'PROPERTY HOLDS' if np.percentile(b,2.5)>0 else 'property not shown');print('EARLY CUT','PAYS '+str(win) if win else 'OPEN' if any3 else 'KILLED')
if 'hE' in A:
    for t in('math','zebra'): f=lambda i:lo(G[t,'hE','right'][i])+lo(G[t,'hR','right'][i])-lo(G[t,'hA','right'][i])-lo(G[t,'hB','right'][i]);print(t,'log odds hE + hR - hA - hB %+.2f'%f(0),np.round(np.percentile(f(1),[2.5,97.5]),2))
