"""len449.py (host, files only; step 449, round i64, Claude's two counts; written 2027-01-02 22:0x before output)
(1) 8K maths + puzzles, .50: items W4 alone ends inside the METHOD's wall: share of the gap by 'the method did not end' / 'both ended, method wrong'; length ratio method / W4 alone on draws both end inside the wall, beside nothing lowered / W4 alone. Claude's kill of 'only reach': method ratio over control ratio > 1.05 with its interval, and not ended >= 1.5 points
(2) what a wall further out by x would return: right answers of W4 alone (and of nothing lowered) that end between the wall and wall * (1 + x), points of all draws; x = .026 (the 8 waiting writes of all heads), .11 (KV scales and zeros), .14 both. Upper bound: takes the longer part as lossless. Claude's bar 2 points. Classes r u v = 4K 8K 16K"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side';R=lambda f:json.load(open(B+f+'.json'))['rows'];g=np.random.default_rng(449)
for c in 'ruv':
    W={int(k):v+128 for k,v in json.load(open(f'wall407_{c}50.json')).items()};w4=R(f'408_{c}');G=[R(f'_q179{c}50Og'),R(f'_q179{c}50Ov')];O=R(f'_q179{c}50Oz');I=sorted({k[:-2] for k in w4});n=len(I);ix=g.integers(n,size=(10000,n));ci=lambda d:'%+.2f [%.2f, %.2f]'%(100*d.mean(),*np.percentile(100*d[ix].mean(1),(2.5,97.5)))
    wall={i:W[G[0][i+'#1']['p']] for i in I};ok=lambda x,i:bool(x['right']) and x['n']<=wall[i];end=lambda x,i:bool(x['stopped']) and x['n']<=wall[i]
    P=lambda Xs,f:np.array([np.mean([f(x[i+s],i) for x in Xs for s in('#1','#2')]) for i in I],float)
    print(c,n,'items, wall about',int(np.median(list(wall.values()))),'| right in the wall: W4 - method',ci(P([w4],ok)-P(G,ok)),'| ended in it',ci(P([w4],end)-P(G,end)),'| ended wrong, method - W4',ci(P(G,lambda x,i:end(x,i) and not x['right'])-P([w4],lambda x,i:end(x,i) and not x['right'])))
    def ratio(Xs):
        d=np.full(n,np.nan)
        for j,i in enumerate(I):
            a=[np.log(x[i+s]['n']) for x in Xs for s in('#1','#2') if end(x[i+s],i)];b=[np.log(w4[i+s]['n']) for s in('#1','#2') if end(w4[i+s],i)]
            if a and b: d[j]=np.mean(a)-np.mean(b)
        return d
    a,b=ratio(G),ratio([O]);f=lambda d:'x %.3f [%.3f, %.3f]'%(np.exp(np.nanmean(d)),*np.exp(np.percentile(np.nanmean(d[ix],1),(2.5,97.5))));print('   length, both ended: method / W4',f(a),'| nothing lowered / W4',f(b),'| method / nothing lowered, same items',f(a-b))
    for x in(.026,.11,.14): h=lambda q,i:bool(q['right']) and wall[i]<q['n']<=wall[i]*(1+x);print(f'   wall x {1+x:.3f}: W4 alone',ci(P([w4],h)),'| nothing lowered',ci(P([O],h)),'| of texts in all beyond the wall and right',ci(P([w4],lambda q,i:bool(q['right']) and q['n']>wall[i])))
