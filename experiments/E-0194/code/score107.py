"""score107.py grade (container) | read (host): step 107, frozen reading. Arms KB (KV only) and JB (joint, KV first), block-wise, cap 60,245,344 B.
Text of score106.py with other names: natural texts -> b/results/pu_d7ARM_*, forced answers of d107_ARM_* -> d107_forced.json. ST, SP, KO, JS come from step 106's own records (d106_forced.json, pu_d6*); one that is not graded there yet is named and left out
Both arms are graded together: nothing is graded or printed before every part of BOTH is in, and read prints nothing before both are graded
read adds, for every pair, the enforced end split into items forced in both arms, in one only, in none (forced = still thinking at 7,392 tokens)"""
import sys,os,re,glob,json
if __name__!='__main__' or sys.argv[1:] not in(['grade'],['read']): sys.exit(__doc__)
cmd=sys.argv[1];s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score106.py')).read()
def r(a,b,n=None):
    global s
    assert s.count(a)==n if n else s.count(a)>0,('score106.py has changed',s.count(a),a);s=s.replace(a,b)
def cut(a,b): assert s.count(a)==1 and s.count(b)==1 and s.index(a)<s.index(b),('score106.py has changed',a,b);return s[s.index(a):s.index(b)]
ARMS=('KB','JB');OLD=('ST','SP','KO','JS');A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'))
if cmd=='grade':
    miss=[]
    for a in ARMS:
        sp=[os.path.basename(f)[:-5] for f in glob.glob(A+f'E-0191/specs/d107_{a}_*.json')];e=f'e35_d7{a}';need=[f'd7{a}_{k:02d}' for k in range(8)]+sp+[e]*os.path.exists(A+f'E-0191/specs/{e}.json');miss+=[n for n in need if not os.path.exists(A+f'E-0194/b/{n}.jsonl.info.json')]+['forced specs of '+a]*(not sp)
    if miss: sys.exit(f'NOT COMPLETE, nothing graded: {miss}')
    s,n=re.subn(r"ORD=\([^)]*\)",f"ORD={ARMS!r}",s);assert n==1
    head=s[:s.index("if cmd=='check':")];s=cut("if cmd=='grade':","assert cmd=='read',__doc__");r('d106','d107');r("d6{a}","d7{a}");r("'d6'+a","'d7'+a",1);assert 'd6' not in s and 'd106' not in s;sys.argv=[sys.argv[0],'grade',*ARMS];exec(head+s)
fn=A+'E-0194/b/results/d107_forced.json';G=json.load(open(fn)) if os.path.exists(fn) else dict(forced={})
if not set(ARMS)<=set(G['forced']): sys.exit('NOT COMPLETE: KB and JB are not both graded')
s,n=re.subn(r"ORD=\([^)]*\)",f"ORD={ARMS+OLD!r}",s);assert n==1
head=s[:s.index("if cmd=='check':")];s=cut("def nat(","for a in N[:-2]:");r("F=D['forced'];","D={k:{**{a:D[k][a] for a in OLD if a in D[k]},**G[k]} for k in('forced','info')};F=D['forced'];",1);r("nat('d6'+a)","nat(('d7' if a in ARMS else 'd6')+a)",1);exec(head+s)
if set(OLD)-set(F): print('not graded in step 106 yet, left out:',sorted(set(OLD)-set(F)))
for a in ARMS:
    z=[np.load(f) for f in sorted(glob.glob(A+f'E-0194/b/d7{a}_0?.jsonl.j107.npz'))];cat=lambda k:np.concatenate([x[k] for x in z]);la,st,fi=cat('last'),cat('state'),cat('first');assert len(la)==634 and (cat('maxb')<=cat('M')).all()
    print(a,f'rows {len(la)}, largest ledger {cat("maxb").max()} of M {cat("M").min()}; texts with KV blocks at 2 bit {(fi>0).sum()}'+(f', whose state was converted {(st>0).sum()}' if a=='JB' else '')+'; forced',D['info'][a])
PR=[('JB','KB'),('JB','SP'),('KB','SP'),('KB','KO'),('JB','JS'),('HC','KB'),('EE','JB')];key=lambda k:k[0]+'|'+k[1]
for nm,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra']),('2-4 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]<5]),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    v={(n,f):np.array([one(n,k,f) for k in I]) for n in N for f in(0,1)};print('##',nm,len(I),'right by 8,192, natural / enforced end:',' | '.join('%s %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean()) for n in N),'| complete by 8,192',{n:round(100*float(np.mean([P[n][k][1]<=8192 and not P[n][k][2] for k in I])),1) for n in N})
    for a,b in PR:
        if a not in N or b not in N: continue
        d=[v[a,f]-v[b,f] for f in(0,1)];R[nm,a,b]=[c(x) for x in d];print('   %s - %s natural %s | enforced %s'%(a,b,*map(q,R[nm,a,b])));nf=np.array([(key(k) in F[a])+(key(k) in F[b]) for k in I])
        print('      enforced, items forced in '+'; '.join(f'{w} {(nf==i).sum()}'+(': %.1f / %.1f, %s'%(v[a,1][nf==i].mean(),v[b,1][nf==i].mean(),q(c(d[1][nf==i]))) if (nf==i).any() else '') for i,w in((2,'both'),(1,'one only'),(0,'none'))))
x=R['all','JB','KB'][1];print('FROZEN, enforced end, JB - KB',q(x),':','JOINT BEATS KV ONLY' if x[1]>0 else 'NO GAIN FROM THE STATE' if x[2]<1.5 else 'OPEN')
