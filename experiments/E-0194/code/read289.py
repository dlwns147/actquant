"""read289.py end | grade WL | WP (gs14, CPU, by gr289.sh) = read179a.py's end rule and grading for the arms of step 289 (driver joint285: ledger by verify285.py)
read289.py read (host) = the FROZEN READING of mk289.py: right of 400 against X on file, item bootstrap (both seeds of an item together), split by task and by why X did not finish; L's tokens against X's up to X's end"""
import os,sys,json,numpy as np
if sys.argv[1]!='read':
    H=os.path.dirname(os.path.abspath(__file__));t=open(H+'/read179a.py').read()
    for a,b in(("p=[sys.executable,HERE+'/verify179.py'","p=[sys.executable,HERE+'/verify285.py',n,E+n+'.jsonl'] if spec(n)['driver']=='joint285' else [sys.executable,HERE+'/verify179.py'"),): assert t.count(a)==1;t=t.replace(a,b)
    t=t[:t.index("if __name__==")];exec(compile(t,H+'/read179a.py','exec'));
    if sys.argv[1:3]==['grade','WL']: inside=lambda V:set()      # one of 400 texts of the withdrawn arm L stopped inside the thinking; the end rule is not run for it: graded as it stands (at most 1 text)
    dict(end=end,grade=grade)[sys.argv[1]]('50',sys.argv[3] if len(sys.argv)>3 else 'a',sys.argv[2]);sys.exit()
CC=sys.argv[2] if len(sys.argv)>2 else 'a';B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';rd=lambda a:json.load(open(B+f'results/side_q179{CC}50{a}.json'))['rows'];Y={a:rd(a) for a in('X','WL','WP','WM') if os.path.exists(B+f'results/side_q179{CC}50{a}.json')};X=Y['X'];K=sorted(X);it=sorted({k.split('#')[0] for k in K});assert len(it)==200;W=np.random.default_rng(0).multinomial(200,[1/200]*200,10000)
def ci(d): return f'{100*d.mean():+.1f} [{100*np.percentile(W@d/200,2.5):.1f}, {100*np.percentile(W@d/200,97.5):.1f}]'
def gen(a):
    o={}
    for s in '01':
        for l in open(B+f'q179{CC}50{a}{s}.jsonl'): r=json.loads(l);o[r['group'],r['seed']]=(r['gen'],r['stopped'])
    return o
gx=gen('X')
for a in Y:
    r=Y[a];assert set(r)==set(K);tk={k.split('#')[0]:r[k]['task'] for k in K};R=lambda t:100*np.mean([r[k]['right'] for k in K if r[k]['task']==t]);nr=sum(r[k]['right'] for k in K);en=sum(r[k]['stopped'] for k in K)
    print(f"{a}: right {nr:.0f} of 400 = {nr/4:.1f} | maths {R('math'):.1f} puzzles {R('zebra'):.1f} | ended {en/4:.1f} % right among ended {100*nr/en:.1f} | full memory {sum(r[k]['full']>0 for k in K)} | tokens {np.mean([r[k]['n'] for k in K]):.0f}")
    if a=='X': continue
    d=np.array([(r[i+'#1']['right']+r[i+'#2']['right']-X[i+'#1']['right']-X[i+'#2']['right'])/2 for i in it]);m=np.array([tk[i]=='math' for i in it]);print(f'   minus X {ci(d)} = {400*d.mean():+.0f} texts ; maths {100*d[m].mean():+.1f} puzzles {100*d[~m].mean():+.1f}')
    F=[k for k in K if X[k]['full']>0];G=[k for k in K if X[k]['full']==0];print(f"   of X's {len(F)} full-memory texts: ended {sum(r[k]['stopped'] for k in F)}, right {sum(r[k]['right'] for k in F):.0f} ; of the other {len(G)}: right {sum(r[k]['right'] for k in G):.0f} against {sum(X[k]['right'] for k in G):.0f}")
    g=gen(a);same=0;df=[]
    for k,(u,s) in gx.items(): v=g[k][0];n=min(len(u),len(v));q=next((j for j in range(n) if u[j]!=v[j]),None);same+=q is None;df+=[] if q is None else [q]
    print(f"   X's text is the start of {a}'s in {same} of 400"+(f', first difference at token {np.median(df):.0f} (median)' if df else ''))
if 'WL' in Y and 'WP' in Y:
    a,b=Y['WP'],Y['WL'];d=np.array([sum(a[i+s]['right']-b[i+s]['right'] for s in('#1','#2'))/2 for i in it]);print('P minus L',ci(d),'(interval across 0: L goes on)')
if 'WM' in Y and 'WP' in Y:
    a,b=Y['WP'],Y['WM'];d=np.array([sum(a[i+s]['right']-b[i+s]['right'] for s in('#1','#2'))/2 for i in it]);print('P minus M',ci(d),'(interval across 0: M goes on)')
