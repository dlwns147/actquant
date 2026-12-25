"""chk83.py: step 83 smoke, tokens. MUST be equal (same rows, batch, GPU): s83_one = s83_ref (s = 1 everywhere is rcmp78); s83_off = s83_m79 (no loss, s = 0 in 8-15 is mix79). Told beside, not required: against the A2F texts on file (batch of 78 / 88: last bits differ with the batch, so rcmp78 itself parts from them). Host or container"""
import json,os,sys
D=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b'))+'E-0194/b/'
def rd(f):
    for l in open(D+f+'.jsonl'): i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);yield r['group'],r['gen']
A={};[A.update(rd(f'A2F_{k:02d}')) for k in range(8)];X={n:dict(rd('s83_'+n)) for n in('ref','one','m79','off','nm','ne','na') if os.path.exists(D+f's83_{n}.jsonl')};bad=0
def cmp(a,b,cut=None):
    o=[]
    for k in a: x,y=a[k],b[k][:cut];o.append(None if x==y else next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),min(len(x),len(y))))
    return o
for a,b in(('one','ref'),('off','m79')):
    if a in X and b in X: f=cmp(X[a],X[b]);ok=set(X[a])==set(X[b]) and len(X[a])==8 and not any(i is not None for i in f);bad|=not ok;print(f's83_{a} = s83_{b}: {ok}, first differing token by row {f}','' if ok else '<-- MUST BE EQUAL')
    else: bad=1;print(a,b,'not in')
for n in X: print(n,'against A2F on file, first differing token (None = equal to 1,200)',cmp(X[n],A,1200),'| lengths',[len(g) for g in X[n].values()],'| </think> at',[g.index(248069) if 248069 in g else None for g in X[n].values()])
sys.exit(int(bad))
