"""par399f.py (host; step 399 d): s399f (100 slots, 2,600 tokens; even texts 'each', odd texts 'fill') against arm Og of the same counter texts (100 slots): the 'each' rows must give Og's tokens. Prints, by rule, the texts equal over the whole length and the first differing tokens"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';L=lambda f:{int(r['rid'].split('_')[1]):r['gen'] for r in map(json.loads,open(D+f))}
a,b,c=L('s399f.jsonl'),L('q179kr1Og.jsonl'),L('q179kr1Og6.jsonl');cut=1665
d=lambda v,w:next((i for i,(x,y) in enumerate(zip(v,w)) if x!=y),min(len(v),len(w)))
for n,o in(('Og, 100 slots',b),('Og6, 60 slots',c)):
    for t,k in(('each',0),('fill',1)):
        q=sorted(d(a[i],o[i][:len(a[i])]) for i in a if i%2==k);print(n,t,'equal over the whole length',sum(x>=2600 for x in q),'of',len(q),'| first difference, quarters',q[len(q)//4],q[len(q)//2],q[3*len(q)//4],'| apart before the first cut',sum(x<cut for x in q))
q=sorted(d(b[i],c[i]) for i in b);print('Og against Og6 (slots only)','equal to 2,600:',sum(x>=2600 for x in q),'of 100 | apart before the first cut',sum(x<cut for x in q))
