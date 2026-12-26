"""score109.py grade ARM (container; SU KU X6) | read (host): step 109 and the static rival SU. Grading text of score106.py with other names and item counts; an arm is graded only when all its parts are in.
read: KU and SU on the 634 items take KB's / SP's recorded result on the 7 items that do not fit; X6 is read on its own 198 items only (upper bound: up to 2.7 MB over the common cap at the end). Right by 8,192, natural / enforced end, paired, 10,000 bootstrap draws"""
import sys,os,re,glob,json
if __name__!='__main__' or sys.argv[1:2] not in(['grade'],['read']): sys.exit(__doc__)
C=os.path.dirname(os.path.abspath(__file__));s=open(C+'/score106.py').read();A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/'
def r(a,b,n=None):
    global s
    assert s.count(a)==n if n else s.count(a)>0,(s.count(a),a);s=s.replace(a,b)
def cut(a,b): assert s.count(a)==1 and s.count(b)==1;return s[s.index(a):s.index(b)]
DEF=dict(K8=('9',8,627),KI=('9',8,634),SU=('6',8,627),KU=('9',8,627),X6=('9',2,198));head=re.sub(r"ORD=\([^)]*\)",f"ORD={tuple(DEF)!r}",s[:s.index("if cmd=='check':")])
if sys.argv[1]=='grade':
    a=sys.argv[2];d,k,n=DEF[a];s0=s;s=cut("if cmd=='grade':","assert cmd=='read',__doc__");r('range(8)',f'range({k})',2);r(',634)',f',{n})',1)
    if d=='9': r('d106','d109');r("d6{a}","d9{a}");r("'d6'+a","'d9'+a",1)
    r('d106_forced.json' if d=='6' else 'd109_forced.json','d109x_forced.json',1);sys.argv=[sys.argv[0],'grade',a];exec(head+s);sys.exit()
s=cut("def nat(","for a in N[:-2]:");r("assert len(o)==634,(n,len(o));","",1);r("[a for a in ORD if a in F]","['KO','SP']",1);r("assert all(set(P[a])==set(I0) for a in N);","",1);exec(head+s)
L=lambda f:json.load(open(od+f)) if os.path.exists(od+f) else dict(forced={});G7,G9=L('d107_forced.json')['forced'],L('d109x_forced.json')['forced'];key=lambda k:k[0]+'|'+k[1]
for a in('KB','JB'): F[a]=G7[a];P[a]=nat('d7'+a)
fall=dict(K8='KB',KI='KB',SU='SP',KU='KB');Ks={g for f in sorted(glob.glob(A+'E-0191/specs/bd9X6_0?.json')) for g in(x['group'] for x in json.load(open(f))['rows'])};T=[k for k in I0 if k[1] in Ks];assert len(T)==198;M=['SP','KO','KB','JB']
for a in('SU','KU','KI','K8'):
    if a not in G9: print('not graded yet:',a);continue
    p=nat(f'd{DEF[a][0]}{a}');assert len(p)==DEF[a][2];b=fall[a];F[a]=dict(G9[a]);P[a]=dict(p)
    for k in I0:
        if k not in p:
            P[a][k]=P[b][k]
            if key(k) in F[b]: F[a][key(k)]=F[b][key(k)]
    M.append(a)
M+=['HC','EE'];X=['X6'] if 'X6' in G9 else []
if X: P['X6']=nat('d9X6');F['X6']=G9['X6'];assert set(P['X6'])==set(T)
PR=[('K8','KB'),('K8','KU'),('K8','KI'),('EE','K8'),('KI','KB'),('KI','KU'),('EE','KI'),('KI','HC'),('KU','KB'),('SU','SP'),('KU','SU'),('KB','SU'),('X6','KU'),('X6','KB'),('EE','KU'),('EE','X6')];z=lambda k:k[0]=='zebra'
for nm,I,N in(('all',I0,M),('maths',[k for k in I0 if not z(k)],M),('puzzles',[k for k in I0 if z(k)],M),('5-6 houses',[k for k in I0 if z(k) and H[k[1]]>=5],M),('198 long-prompt puzzles',T,M[:-2]+X+M[-2:]),('198, 5-6 houses',[k for k in T if H[k[1]]>=5],M[:-2]+X+M[-2:])):
    v={(n,f):np.array([one(n,k,f) for k in I]) for n in N for f in(0,1)};print('##',nm,len(I),'natural / enforced:',' | '.join('%s %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean()) for n in N))
    for a,b in PR:
        if a in N and b in N: R[nm,a,b]=[c(v[a,f]-v[b,f]) for f in(0,1)];print('   %s - %s natural %s | enforced %s'%(a,b,*map(q,R[nm,a,b])))
x=R.get(('198 long-prompt puzzles','X6','KU'))
if x: x=x[1];print('FROZEN, 198, X6 - KU enforced',q(x),':','BUILD J6' if x[1]>0 else 'DROP THE STATE STAGE AT THIS CAP' if x[2]<3 else 'OPEN')
