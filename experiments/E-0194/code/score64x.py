"""score64x.py: step 64x. Readers' lines (x64/part*/answer.md) against key.json. Host python, no GPU.
wrong cells: HELD = committed value is gold; WRONG = another value; OPEN. right cells: check = committed value is the table's. Interval: bootstrap over puzzles."""
import json,re,glob,collections,numpy as np
O='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/x64/';K=json.load(open(O+'key.json'))
MO=('jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec');MF=('january','february','march','april','may','june','july','august','september','october','november','december','sept')
def n(s):
    s=re.sub(r'[^a-z0-9]','',str(s).lower());return s[:3] if s in MF or s in MO else s
A={};bad=0
for f in sorted(glob.glob(O+'part*/answer.md')):
    c=0
    for l in open(f):
        m=re.match(r'\W*(\d+)\.(\d+)\s*\|\s*([^|]*?)\s*(\||$)',l)
        if m: A[int(m[1]),int(m[2])]=m[3];c+=1
        elif l.strip(): bad+=1
    print(f.split('/')[-2],c,'lines')
Q=[];same=0
for i,c in enumerate(K):
    for j,(h,a,g,t,w) in enumerate(c['cells']):
        if w=='wrong' and n(g)==n(t): same+=1;continue
        v=A.get((i,j))
        if v is None: Q.append((c['arm'],c['k'],w,'MISSING'));continue
        o=re.sub(r'\W','',v).upper()=='OPEN'
        Q.append((c['arm'],c['k'],w,'OPEN' if o else 'GOLD' if n(v)==n(g) else 'TABLE' if n(v)==n(t) else 'OTHER'))
print('questions',sum(len(c['cells']) for c in K),'answered',len(A),'unparsed lines',bad,'| "wrong" cells differing from gold only in spelling (left out)',same)
rng=np.random.default_rng(0)
def rate(q,S):
    d=collections.defaultdict(lambda:[0,0])
    for _,k,_,v in q: d[k][0]+=v in S;d[k][1]+=1
    x=np.array(list(d.values()),float);j=rng.integers(0,len(x),(10000,len(x)));b=x[j].sum(1);b=100*b[:,0]/b[:,1];return '%.1f [%.1f, %.1f]'%(100*x[:,0].sum()/x[:,1].sum(),*np.percentile(b,(2.5,97.5)))
for name,arms in(('ALL',('A2u','A2u2','F1u','F1u2')),('A2 (keeps)',('A2u','A2u2')),('F1 (forgets)',('F1u','F1u2'))):
    q=[x for x in Q if x[0] in arms];r=[x for x in q if x[2]=='right' and x[3]!='MISSING'];w=[x for x in q if x[2]=='wrong' and x[3]!='MISSING']
    if not r or not w: continue
    print(f'{name}: right cells n={len(r)} table value committed',rate(r,('GOLD','TABLE')),'open',rate(r,('OPEN',)))
    print(f'   wrong cells n={len(w)} HELD',rate(w,('GOLD',)),'| WRONG',rate(w,('TABLE','OTHER')),'(the table\'s own',rate(w,('TABLE',))+')','| OPEN',rate(w,('OPEN',)))
print('missing',sum(x[3]=='MISSING' for x in Q))
