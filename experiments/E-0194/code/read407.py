"""read407.py (host; step 407): frozen reading of mk407.py, written before output (01-01 17:5x). Added after the user's question on the score, before output: the same Oz at the TARGET length against the method at .60, where no text is cut by memory and the cuts differ by unit (at .50 every KV unit and 617 to 674 of 768 heads end at 2 bit: a score sets only the TIME there): right, Oz - Og(.60) >= 3 above 0 = room for a score at .60; upper end < 3 = none
 CORRECTED 01-01 18:2x on p199, before this reader was run: the wall files hold the last block boundary the walk affords; generation runs on through that block, and all 906 memory-cut Og and Ov texts end exactly 128 tokens past it. The wall used is + 128"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0);R=lambda f:json.load(open(B+f+'.json'))['rows'];P=.8335
Or=dict(r=(.706,.826),u=(.764,.831),v=(.834,.910));A,C=[],[]
ci=lambda b,p:'[%.2f, %.2f]'%tuple(np.percentile(b,(p,100-p)))
word=lambda d,b,p:'YES' if d>=3 and np.percentile(b,p)>0 else 'NO (upper end < 3)' if np.percentile(b,100-p)<3 else 'OPEN'
for c,n in(('r','4K'),('u','8K'),('v','16K')):
    W={int(k):v+128 for k,v in json.load(open(f"wall407_{c}50.json")).items()};Z=R(c+'50Oz');G=[R(c+'50Og'),R(c+'50Ov')];S=R(c+'60Og');J=sorted({i[:-2] for i in Z});assert len(J)==200 and len(Z)==400;I=g.integers(200,size=(20000,200));T=np.array([Z[j+'#1']['task'] for j in J])
    m=lambda w,k,wall=True:100*np.array([np.mean([bool(x[j+s][k]) and (not wall or x[j+s]['n']<=W[x[j+s]['p']]) for x in w for s in('#1','#2')]) for j in J])
    d=m([Z],'stopped')-m(G,'stopped');r=m([Z],'right')-m(G,'right');e=m([Z],'right',False)-m([S],'right',False);b,be=d[I].mean(1),e[I].mean(1);A.append((d.mean(),b));C.append((e.mean(),be))
    q=[np.log(Z[i]['n']/x[i]['n']) for x in G for i in Z if Z[i]['stopped'] and x[i]['stopped']]
    print(n,'ended inside the wall: nothing lowered %.1f, method %.1f, original %.1f to %.1f'%(m([Z],'stopped').mean(),m(G,'stopped').mean(),100*Or[c][0],100*Or[c][1]),'| CUTS Oz - Og %+.2f'%d.mean(),ci(b,P),word(d.mean(),b,P),'(maths %+.1f, puzzles %+.1f)'%tuple(d[T==t].mean() for t in('math','zebra')),'| right inside %+.2f'%r.mean(),ci(r[I].mean(1),2.5),'| tokens, both end, Oz / Og %.3f'%np.exp(np.mean(q)))
    print('    .60, target length: right, nothing lowered %.1f, method %.1f | ROOM %+.2f'%(m([Z],'right',False).mean(),m([S],'right',False).mean(),e.mean()),ci(be,P),word(e.mean(),be,P))
for t,X in(('CUTS, mean of three lengths',A),('ROOM AT .60, mean of three lengths',C)): d=np.mean([x[0] for x in X]);b=np.mean([x[1] for x in X],0);print(t,'%+.2f'%d,ci(b,2.5),'(95 %)',word(d,b,2.5))
