"""forks159m.py (host, numpy only): step 159 M, forks for the PRICES OF THE MIDDLE WIDTHS 8 > 6 > 4 > last, on the 32 texts, event tokens, fit / withheld halves and 15 head groups of forks158.py (imported, not edited). Driver joint159b.py, spec names f163m_00..15
  spec    writes f163m_00..15 and exch163m.json (the B sides of the frozen test, beside this file)      bytes   what every step of every group frees      test   ledgers, equal bytes, design
STAGE of a group = 8, 6, 4 or L (last). Width of a head at stage w: its LAST width if that is >= w (then it is already in the last store); else w if the constants serve it there (use159b.json); else it STAYS AT THE WIDTH ABOVE (8, or 6 at stage 4), and goes down at the group's next step. So the state of a group
        depends on its stage only, not on the way there, and stage L is f158's '8 > last'
STEPS   8 > 6, 6 > 4, 4 > L. Forks measure 8 > 6 and 8 > 4 from 8 bit in one event; 8 > L is f158's row of the same text and event. Step prices = differences of paired rows (price159m.py). NOT measured: that a head which stopped at 6 bit was rounded once more than one that jumped (encode error at 6 bit .0005 of the matrix, at 4 bit .0075)
FIT TEXTS   (16): R, 15 groups to stage 6, 15 to stage 4 = 31 rows           TEST TEXTS (16): R and 12 rows B = one event, TWO OR THREE groups to stage 6 or 4 that free as much as one group 8 > L (at most 20 % off, near ones preferred: stage 4 of one slow group + stage 6 of another is 13 to 20 % too much; both sides are read per freed byte); A = the 8 rows 'one group 8 > L' of that text in f158, not run again
            All groups of B are among the 8 whose 8 > L row that text has in f158, so B can be read against THE SAME groups at 8 > L, share of bytes by share of bytes: the width alone
            B rows: 8 of a text from all such sets, 4 (where the text has them) only from the six groups that are dearest at 8 > L on the FIT texts of f158 (g07 g08 g09 g12 g13 g14): against a cheap group A they are where the spread side can lose. Drawn by a fixed seed so that every (group, stage) comes about equally often; no output of a middle width was seen
PART    one fit and one test text of the same event time, 44 rows (peak calculated 28.4 GiB: 10.5 + .386 a row from f158 / j157, + .018 for two more stores)
CUT     (step time with middle stores is about 27 ms longer, so whole texts would take over 4 GPU-h) texts with the EARLY event stop 5,760 tokens after it (f158: about 7,000). Lost: delays 5,760 to 7,168. The last window (4,097 to 7,168) is then seen on its first half only and is carried over by the group's own 8 > L curve"""
import json,os,sys,collections,itertools,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,mk159b as B
MK=F.MK;R=F.R;STG=(8,6,4,'L');NP=16;NB=12;SEED=163;REACH=5760;DEAR=(7,8,9,12,13,14);TOL=.2;XF=os.path.join(HERE,'exch163m.json');W2=B.W2
MF=os.path.join(HERE,'mid159m.json');MID=json.load(open(MF)) if os.path.exists(MF) else B.MID      # names of the middle stores and their constants; written by go159m.sh prepare
def width(x,s):
    if s=='L' or W2[x]>=s and s!=8: return W2[x]
    if s==8: return 8
    return s if B.may(x,s) else width(x,6) if s==4 else 8
def heads(g): return [F.X(h) for h in g['heads']]
def stage_bytes(U=None): return np.array([[sum(B.c(8)-B.c(width(x,s)) for x in heads(g)) for g in (U or F.units())['groups']] for s in(6,4,'L')],float)      # [stage, group] freed since 8 bit
def move(g,a,b):
    """group from stage a to b -> (m = [[w, heads]], s = heads to the last store); heads whose width does not change are left out"""
    m={};s=[]
    for x in heads(g):
        u,v=width(x,a),width(x,b)
        if u==v and not(v==W2[x]==8): continue
        assert v<u,(x,u,v)
        if v==W2[x]: s.append(x)
        else: m.setdefault(v,[]).append(x)
    return [[w,sorted(q)] for w,q in sorted(m.items(),reverse=True)],sorted(s)
def join(n,mv,k=(),new=None):
    """one table entry from several moves"""
    m={};s=[]
    for a,b in mv: s+=[b] if b else []; [m.setdefault(w,[]).append(q) for w,q in a]
    e={}
    if m: e['m']=[[w,sorted(sum(m[w],[]))] for w in sorted(m,reverse=True)]      # all heads that go to one width at one token = one conversion
    if s: e['s']=[sorted(sum(s,[]))]
    if k: e['k']=[list(v) for v in k]
    if new: e['new']=new
    return [int(n),e]
def table(n,sets,G): return [join(n,[move(G[g],8,s) for g,s in sets])]
name=lambda sets:'_'.join(f'g{g:02d}s{s}' for g,s in sets)
def pool(A,tol=TOL):
    """all sets of 2 or 3 groups, stages 6 or 4, with the bytes of one group 8 > L"""
    b=A[2].mean();o=[]
    for k in(2,3):
        for g in itertools.combinations(range(15),k):
            for s in itertools.product((6,4),repeat=k):
                f=sum(A[0 if v==6 else 1][i] for i,v in zip(g,s))
                if abs(f/b-1)<=tol: o.append((tuple(zip(g,s)),f))
    return o
def draw(A):
    """16 texts x 12 sets"""
    P=pool(A);r=np.random.default_rng(SEED);u=collections.Counter();out=[];seen=collections.Counter()
    for t in range(16):
        q=[];own={(8*(t%8)+j)%15 for j in range(8)};Pt=[p for p in P if all(g in own for g,_ in p[0])];nd=lambda p:sum(g in DEAR for g,_ in p[0])/len(p[0]);Q=[p for p in Pt if nd(p)==1];Q=Q if len(Q)>=8 else [p for p in Pt if nd(p)>=.5]
        for j in range(NB):
            C=[p for p in (Pt if j<8 or not Q else Q) if p[0] not in q];w=np.array([sum(u[v] for v in p[0])/len(p[0])+3*seen[p[0]]+r.random()*.5+20*abs(p[1]/A[2].mean()-1) for p in C]);p=C[int(np.argmin(w))][0];q.append(p);seen[p]+=1
            for v in p: u[v]+=1
        out.append(q)
    return out,u
def old():
    """the 32 texts as f158 ran them: {(role, h, k): (R row, prompt, event)}, k = running number inside its cell, order of forks158.design"""
    I={}
    for i in range(16):
        for x in json.load(open(R+f'f158_{i:02d}.json'))['rows']:
            if x['meta']['arm']=='R': I[x['group']]=x
    o={}
    for x,role,h,k in F.design(): y=I[x['group']];f=y['meta']['fork'];assert f['role']==role and f['h']==h;o[role,h,k]=(x,len(y['prompt_ids']),f['t'])
    assert len(o)==32;return o
def rows(x,p,n,sets,role,h,G,A):
    end=min(F.L,n+REACH);R_=MK.row(x,'R',end,F.FAR);R_['meta']['fork']=dict(role=role,h=h,t=n,sets=None);o=[R_]
    for q in sets:
        T=table(n,q,G);y=MK.row(x,'R',end,F.FAR,'Tab',name(q));f=int(sum(A[(6,4,'L').index(s)][g] for g,s in q));V=B.walk({a:e for a,e in T},p,end);assert all(F.UB+F.WIN+F.blk(m)*F.HB[4]-v[1]==(f if m>=n else 0) for m,v in V.items()),(y['rid'],'bytes');y['meta'].update(tab=T,fork=dict(role=role,h=h,t=n,sets=[list(v) for v in q],freed=f));o.append(y)
    return o
def spec():
    U=F.units();G=U['groups'];A=stage_bytes(U);O=old();D,u=draw(A);json.dump(dict(sets=[[[list(v) for v in q] for q in d] for d in D],bytes=A.tolist()),open(XF,'w'));fit=[((g,s),) for s in(6,4) for g in range(15)];st=[];tk=0;show(A);head=dict(MK.Z.head(),mid=MID)
    for i in range(NP):
        h,k=i%2,i//2;r=[]
        for role,q in(('fit',fit),('test',D[8*h+k])): x,p,n=O[role,h,k];r+=rows(x,p,n,q,role,h,G,A)
        assert len(r)==44 and len({y['rid'] for y in r})==44;json.dump(dict(head,rows=r),open(R+f'f163m_{i:02d}.json','w'));st.append(max(len(y['prompt_ids'])+y['n_end'] for y in r));tk+=sum(y['n_end'] for y in r)
    # step time: f158 on a free L40S 86 ms at 50 rows, d59b (no KL records) 42 ms at 25; 44 rows 77 ms; two more stores +27 ms (s159b against s159bo, 16 rows)
    ms=77+27;t=[(s*ms/1000+75)/3600 for s in st];print(f'f163m_00..15 written: {16*44} rows, {tk:,} tokens, steps a part {sorted(set(st))}; {sum(t):.2f} GPU-h on a free L40S at {ms} ms a step + 75 s to load ({min(t):.2f} to {max(t):.2f} a part), + .07 for the first part on a card without the compiled kernels; shared cards ran f158 at 1.4 times the time; peak {10.5+44*(.386+.018):.1f} GiB, calculated');print('B sides, times each (group, stage) is used:',{s:[u[g,s] for g in range(15)] for s in(6,4)},'; sets of two / three groups',collections.Counter(len(q) for d in D for q in d),'; different sets',len({q for d in D for q in d}))
def show(A=None):
    A=stage_bytes() if A is None else A;print('bytes freed since 8 bit, by group: stage 6 | stage 4 | last ; steps 8>6 / 6>4 / 4>last; heads that stay at the width above at stage 6, at stage 4')
    for i,g in enumerate(F.units()['groups']): x=heads(g);print(f"  {g['name']} {A[0,i]:8.0f} | {A[1,i]:8.0f} | {A[2,i]:8.0f} ; {A[0,i]:7.0f} / {A[1,i]-A[0,i]:7.0f} / {A[2,i]-A[1,i]:7.0f} ; {sum(width(v,6)==8 for v in x)}, {sum(width(v,4)>max(4,W2[v]) for v in x)} of {len(x)}")
    print(f'  all  {A[0].sum():.0f} | {A[1].sum():.0f} | {A[2].sum():.0f}; one KV block 4>3 {F.HB[4]-F.HB[3]}, 3>2 {F.HB[3]-F.HB[2]}')
def test():
    U=F.units();G=U['groups'];A=stage_bytes(U);assert (A[2]==[g['bytes'] for g in G]).all() and (np.diff(A,axis=0)>0).all() and (A[0]>0).all()
    for g in G:      # any way down = the same widths and bytes
        for way in((8,6,4,'L'),(8,6,'L'),(8,4,'L'),(8,'L')):
            T=[join(256+128*i,[move(g,a,b)]) for i,(a,b) in enumerate(zip(way,way[1:]))];V=B.walk({n:e for n,e in T},100,900)
            for i,s in enumerate(way[1:]): n=256+128*i;assert F.UB+F.WIN+F.blk(n)*F.HB[4]-V[n][1]==A[(6,4,'L').index(s)][G.index(g)]
            H=B.cost_at({n:e for n,e in T},900);assert all(H.width(x)==W2[x] and H.w.get(x)==B.GONE for x in heads(g))
    D,u=draw(A);P=dict(pool(A));assert all(len(set(d))==NB for d in D) and all(q in P for d in D for q in d);c=[u[g,s] for g in range(15) for s in(6,4)];assert min(c)>=2,c;print(c);off=sorted(abs(P[q]/A[2].mean()-1) for d in D for q in d);print('bytes of B over one group, off by: median %.1f %%, 90 %% of sets below %.1f %%'%(100*off[96],100*off[172]));print('forks159m TEST PASS: every way down frees the same bytes; sets with the bytes of one group',len(P),'; (group, stage) used',min(c),'to',max(c),'times')
if __name__=='__main__': dict(spec=spec,bytes=show,test=test)[sys.argv[1]]()
