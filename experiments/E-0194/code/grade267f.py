"""grade267f.py = grade266f.py + the arms of step 267 (Y = Xy, X = Xq, S = Xs, N = Np) and, for each slip, WHERE the right value stood: far = a value the story step changes (read from the story), copy = one that only had to be carried from the line before; same rules
 grade266f.py (python3 -I, CPU): step 266, the DECISIVE reading by p128, frozen before the full outputs: CONTENT = the four tracked values of a line (person at, object at, sees, belief), wording of the note in round brackets ignored
 right    all four equal the rule's values at that step        unread  line written but the four values cannot be read        missing  no line
 slip     a written line that does NOT follow by the task's rule from the arm's own line before (or the line before is unreadable): a new content error; the rest of the wrong ones are carried on
FROZEN: task dropped if A ends by itself in < 95 %, or A right < 50 %; content loss exists if E - B right, upper end < 0 with point <= -10; F - Z right lower end > 0: forgetting helps here, upper end < 0: it costs here, else level. Told beside: slips a 100 written steps, by 1K tokens of position"""
import os,sys,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import grade266 as G;import numpy as np,re
G.ARMS.update(Y='q179t66Xy',X='q179t66Xq',S='q179t66Xs',N='q179t66Np');G.WHAT.update(Y='state 8 (rule of X), KV 2',X='OUR METHOD, equal reach cap',S='ours, state heads shuffled',N='PM-KVQ, plain 8-bit state, same cap')
tok,I=G.load();K=sorted(I);Y={}
def one(x,text):
    n=len(x['G']);r=np.full(n,3);sl=np.full(n,0);wr={}
    for l in text.split('\n'):
        m=re.match(r'\s*- Step (\d+):',l)
        if m and int(m[1])<n: wr.setdefault(int(m[1]),l)
    for i,l in wr.items():
        f=G.fields(l)
        if not f: r[i]=2;sl[i]=1;continue
        r[i]=int(tuple(f)!=tuple(x['st'][i]));p=G.fields(wr[i-1]) if i-1 in wr else None
        if r[i] and not(i and p and G.rule(p,x['S'][i],x['a'],x['o'])==f): sl[i]=1
    return r,sl
for a,n in G.ARMS.items():
    f=G.D+f'E-0194/b/{n}.jsonl'
    if not os.path.exists(f): print(a,'not there');continue
    T={}
    for l in open(f):
        r=json.loads(l);g=r.get('gen');t=r.get('text') or tok.decode(g);s=r.get('stopped');s=(r.get('finish')=='stop' if s is None else s);T[r['group']]=(*one(I[r['group']],t),bool(s),len(g) if g else 0)
    if len(T)!=len(K): print(a,'has',len(T),'of',len(K),': not read');continue
    Y[a]=T
W=G.rng(len(K));print('arm | ended by itself % | right of required | unread | missing | slips a 100 written | first wrong step, median')
for a in Y:
    R=np.stack([Y[a][g][0] for g in K]);S=np.stack([Y[a][g][1] for g in K]);fw=[np.argmax(r==1) if (r==1).any() else len(r) for r in R]
    print(f"{a} {G.WHAT[a]:34} | {100*np.mean([Y[a][g][2] for g in K]):.0f} | {100*(R==0).mean():.1f} | {100*(R==2).mean():.2f} | {100*(R==3).mean():.2f} | {100*S.sum()/max((R<3).sum(),1):.2f} | {np.median(fw):.0f} | tokens {np.mean([Y[a][g][3] for g in K]):.0f}")
print('pairs: right of required, points | slips a 100 required steps')
for a,b in('BA','ZA','CB','ZB','DZ','EB','ED','FZ','FB','YZ','EY','XN','XS','XZ','NB'):
    if a in Y and b in Y:
        o=[]
        for k,h in((0,lambda r:r==0),(1,lambda s:s==1)): d=np.array([100*(h(Y[a][g][k]).mean()-h(Y[b][g][k]).mean()) for g in K]);q=W@d/len(K);o.append('%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(q,[2.5,97.5])))
        print(f'{a} - {b}:',' | '.join(o))
M=np.stack([[i==0 or I[g]['st'][i]!=I[g]['st'][i-1] for i in range(len(I[g]['G']))] for g in K]);print('slips a 100 steps where the story changes a value | where all values are carried;',M.mean().round(3),'of steps change')
for a in Y: q=np.stack([Y[a][g][1] for g in K]);print(a,'%.2f | %.2f'%(100*q[M].mean(),100*q[~M].mean()))
P=np.stack([I[g]['pos'] for g in K]);print('right by position (1K tokens)')
for lo in range(0,10): m=(P>=1000*lo)&(P<1000*lo+1000);print(lo,'K',m.sum(),'  '.join(f"{a} {100*(np.stack([Y[a][g][0] for g in K])[m]==0).mean():.1f}" for a in Y))
