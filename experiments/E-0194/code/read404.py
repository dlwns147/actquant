"""read404.py (host; step 404): frozen reading of mk404.py, written before output. 8K (Og = mean of Og and Ov) and 4K with equal weight, an item's rows together, 97.5 % a contrast"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
def rows(c,a): r=json.load(open(B+f'{c}50{a}.json'))['rows'];assert len(r)==400,(c,a);return r
O={'u':[rows('u','Og'),rows('u','Ov')],'r':[rows('r','Og')]};A={a:{c:rows(c,a) for c in 'ur'} for a in('Oj','Ol')};f=lambda d,b,q=1.25:'%+.2f [%.2f, %.2f]'%(d,*np.percentile(b,(q,100-q)))
def gap(X,Y,k='right'):
    """X, Y {cell: [runs]} -> per cell, per task arrays of item means"""
    o={}
    for c in 'ur':
        m=lambda w:{j:100*np.mean([r[j+s][k] for r in w for s in('#1','#2')]) for j in sorted({i[:-2] for i in w[0]})};x,y=m(X[c]),m(Y[c]);assert set(x)==set(y);o[c]={t:np.array([x[j]-y[j] for j in x if w_[c][j]==t]) for t in('math','zebra')}
    return o
w_={c:{i[:-2]:x['task'] for i,x in O[c][0].items()} for c in 'ur'}
def boot(o,cells='ur',tasks=('math','zebra')):
    pt=np.mean([np.concatenate([o[c][t] for t in tasks]).mean() for c in cells]);b=np.mean([sum(x[g.integers(len(x),size=(20000,len(x)))].sum(1) for x in(o[c][t] for t in tasks))/sum(len(o[c][t]) for t in tasks) for c in cells],0);return pt,b
for c,n in(('u','8K'),('r','4K')): print(n,'right / ended',{a:tuple(round(float(100*np.mean([x[k] for r in w for x in r.values()])),1) for k in('right','stopped')) for a,w in(('Og',O[c]),('Oj',[A['Oj'][c]]),('Ol',[A['Ol'][c]]))})
V={}
for a in('Oj','Ol'):
    Y={c:[A[a][c]] for c in 'ur'};o=gap(O,Y);V[a]=boot(o);print('Og -',a,'POOLED',f(*V[a]),'| 8K',f(*boot(o,'u')),'| 4K',f(*boot(o,'r')),'| maths',f(*boot(o,'ur',('math',))),'| puzzles',f(*boot(o,'ur',('zebra',))),'| ended',f(*boot(gap(O,Y,'stopped'))))
    for c in 'ur': b=[(x[i]['right'],Y[c][0][i]['right'],np.log(Y[c][0][i]['n']/x[i]['n'])) for x in O[c] for i in x if x[i]['stopped'] and Y[c][0][i]['stopped']];print('   ',c,'both ended',len(b),'right %.1f / %.1f'%tuple(100*np.mean([z[:2] for z in b],0)),'tokens / Og %.3f'%np.exp(np.mean([z[2] for z in b])))
print('Oj - Ol',f(*boot(gap({c:[A['Oj'][c]] for c in 'ur'},{c:[A['Ol'][c]] for c in 'ur'})),q=2.5))
keep=all(d>=3 and np.percentile(b,1.25)>0 for d,b in V.values());ret=[a for a,(d,b) in V.items() if np.percentile(b,98.75)<3];print('VERDICT','KEEP the joint prices' if keep else f'RETIRE the joint prices: {ret} is as good' if ret else 'OPEN, parked')
