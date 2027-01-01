"""read414.py CELL .. (host): frozen reading of mk414b.py: O2 (the method at PM-KVQ @5's measured peak) - H, whole right rate, item pairs, 95 %. Beside (no verdict): O3 - Og, O3 - N A I (98.75 % each, all four), maths, puzzles, ended"""
import sys,json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(414);X={}
R=lambda c,a:json.load(open(B+f'{c}50{a}.json'))['rows']
def d(c,a,b,k='right',t=None):
    x,y=R(c,a),R(c,b);assert set(x)==set(y) and len(x)==400;J=sorted({i[:-2] for i in x if t in(None,x[i]['task'])});return 100*np.array([np.mean([x[j+s][k]-y[j+s][k] for s in('#1','#2')]) for j in J])
def f(v,q=2.5):
    bs=np.mean([x[g.integers(len(x),size=(20000,len(x)))].mean(1) for x in v],0);return '%+.2f [%.2f, %.2f]'%(np.mean([x.mean() for x in v]),*np.percentile(bs,(q,100-q)))
C=sys.argv[1:]
for cc in [[c] for c in C]+([C] if len(C)>1 else []):
    print('+'.join(cc),{a:round(float(np.mean([100*np.mean([x['right'] for x in R(c,a).values()]) for c in cc])),1) for a in('O3','Og','H','N','A','I')});print('  O3 - H',f([d(c,'O3','H') for c in cc]),'<- frozen | ended',f([d(c,'O3','H','stopped') for c in cc]),'| maths',f([d(c,'O3','H',t='math') for c in cc]),'| puzzles',f([d(c,'O3','H',t='zebra') for c in cc]));print('  O3 - Og',f([d(c,'O3','Og') for c in cc]),*[f"| O3 - {a} {f([d(c,'O3',a) for c in cc],.625)}" for a in 'NAHI'])
