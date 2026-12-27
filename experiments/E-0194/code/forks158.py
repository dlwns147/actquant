"""forks158.py (host, numpy only; torch free): step 157b / 158, the DESIGN of the price measurement, and the three things every 158 analysis shares: units, ledger, converter. Imports mk157.py (texts, bytes, row), does not edit it.
  spec     writes specs f158_00..15 (fork rows, 2 texts x 25 rows) and f158_16 (forks at the first generated token, see LONG), plus forks158.json beside this file (units); prints units, rows, tokens, GPU time
  units    prints the state groups only          test   torch-free tests of units, ledger, converter, design
UNITS
  state    all 768 heads; the 18 of HX1017 width 8 free nothing and are left out. The other 750 free 7,600,384 B = 29.0 cuts of a KV block 4 > 3. 15 groups of about equal bytes (506,692 B, one head at most off):
           3 bands of native memory (grp194.npz 'mem', writes; what may predict how damage builds up after the lowering) x 5 ranks of price per freed byte (p103, I = conversion + later writes at the head's HX1017 width, mean of 32 texts x 3 switch times: accuracy free). Equal bytes = two KV cuts,
           so EVERY group against EVERY KV pair is an equal-byte exchange (within 3.4 % for 4 > 3, .3 % for 3 > 2)
  KV       a pair of neighbouring blocks at 4 ages: new (the last two), young, mid, old (blocks 0, 1; hold the prompt); rows b@3 (4 > 3) and b@2 (4 > 3 > 2 in one event); second cut given the first = b@2 - b@3
FORKS     one event a row, at t = first multiple of 128 at or after prompt + 1,024 or prompt + 4,096 written tokens; then the row runs to 8,192. R = the same text with nothing lowered, in the same batch (tap157 needs that)
  fit texts (16, 8 at each time): R, 15 groups, 4 b@3, 4 b@2, and 1 group + b@3 (24 forks)       test texts (16, 8 at each time): R, 4 b@3, 4 b@2, 8 groups g, the same 8 groups each on top of one b@3 (24 forks)
  A text sees ONE time: units are compared inside a text, texts differ far more than units. Halves drawn by prompt length and task before any output (SEED)
  exchanges of a test text: E1 = g against b@3 (8 x 4); E2 = b@3 + g against b@2 (8): both measured whole, no additivity assumed. b@3 + g against g and b@3 = the test of additivity
  LONG     plan.md 157b (b): lowering at the FIRST generated token of a long prompt. The 32 prompts have at most 166 tokens = no finished KV block, so 2 fit texts are cut: their own first 2,048 tokens (rounded) count as prompt (deployed prefill), forks at n = prompt; no price is fitted on them
TABLE FORMAT (JSON list, in the order of events): [n, "S", [[layer, head], ..]]   [n, "K", block, width]   [n, "N", width] = blocks completed at n and later are written at this width (2 = 3 and an immediate cut)
  to158(table, ..) is the ONE converter to joint158.py's / mk158.py's rows [[n, {"s": [[x ..]], "k": [[b, w]], "new": w}], ..], x = 32 layer + head"""
import json,os,sys,collections,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk157 as MK
R,WIN,blk,UB,PB,FAR,L=MK.R,MK.WIN,MK.blk,MK.UB,MK.PB,MK.FAR,MK.L;HB={4:MK.b8,3:MK.b4,2:MK.b2};D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/' if os.path.isdir('/data-store1/leesangjun') else '/SSD/actquant_rloop/'
SEED=158;TW=(1024,4096);NAGE=4;AGE=('new','young','mid','old');UF=os.path.join(HERE,'forks158.json');NB=16
def width(): b=np.load(D+'E-0194/bits130.npz')['HX'];assert b.shape==(768,);return b.astype(int)
cost=lambda w:2048*w+2624 if w>2 else 7488      # bytes of a head: codes, FP16 scales, queue (mk158.py)
def build():
    w=width();f=np.array([cost(8)-cost(int(v)) for v in w]);assert 96+768*cost(8)==UB and UB-f.sum()==PB and set(w)=={2,3,4,6,8}
    I=np.concatenate([np.load(D+f'E-0191/out/f/p103_KIVI_s0_{k}.npz')['st_I'] for k in('0-8','8-16','16-24','24-32')]);assert I.shape==(32,3,24,32,5,2) and np.isfinite(I).all()
    I=I.sum(-1).mean((0,1)).reshape(768,5);pr=I[np.arange(768),[{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w]]/np.maximum(f,1);mem=np.load(D+'E-0194/grp194.npz')['mem'].reshape(-1);use=np.nonzero(f)[0]
    def cut(o,k):      # equal bytes: a head goes where the middle of its bytes falls
        c=np.cumsum(f[o])-f[o]/2;return [o[(c*k/f[o].sum()).astype(int)==i] for i in range(k)]
    G=[]
    for b,m in enumerate(cut(use[np.argsort(mem[use],kind='stable')],3)):
        for r,g in enumerate(cut(m[np.argsort(pr[m],kind='stable')],5)): g=np.sort(g);G.append(dict(name=f'g{len(G):02d}',mem_band=('fast','middle','slow')[b],price_rank=r,bytes=int(f[g].sum()),heads=[[int(x)//32,int(x)%32] for x in g],mem=float(np.median(mem[g])),price=float(pr[g]@f[g]/f[g].sum()),widths={str(v):int((w[g]==v).sum()) for v in(2,3,4,6)}))
    return dict(groups=G,left_out=[[int(x)//32,int(x)%32] for x in np.nonzero(f==0)[0]],width=w.tolist())
def units(): return json.load(open(UF)) if os.path.exists(UF) else build()
# ---------------------------------------------------------------- table, ledger, converter
X=lambda h:32*h[0]+h[1]
def bytes_of(U=None): w=(U or units())['width'];return np.array([cost(8)-cost(v) for v in w])
def grid(p,end): return list(range(max(p//128+1,2)*128,end+1,128))      # tokens at which a block is finished (the first at 256)
def order(T): return sorted(T,key=lambda e:(e[0],{'N':0,'S':1,'K':2}[e[1]]))
def ledger(T,p,end,U=None):
    """[bytes at n = p + 1 .. end], widths of all blocks at the end; own code, not mk158's"""
    f=bytes_of(U);by=collections.defaultdict(list);b=[4]*blk(p);st=UB;ph=4;gone=set();out=[]
    for e in order(T): by[e[0]].append(e)
    def act(n):
        nonlocal st
        for e in by.pop(n,[]):
            if e[1]=='S':
                for h in e[2]: x=X(h);assert x not in gone,('head twice',h);gone.add(x);st-=int(f[x])
            elif e[1]=='K': assert 0<=e[2]<len(b) and e[3]<b[e[2]] and e[3] in(2,3),('block',e);b[e[2]]=e[3]
    now=lambda:st+WIN+sum(HB[w] for w in b);act(p);at=p+1
    for n in grid(p,end):
        out+=[now()]*(n-at);at=n;ph=next((e[2] for e in by.get(n,[]) if e[1]=='N'),ph);b.append(ph);act(n);assert len(b)==blk(n)
    out+=[now()]*(end+1-at)
    assert not [n for n in by if n<=end],('events at tokens that are no event',list(by)[:4]);return np.array(out),b
def to158(T,p=None,end=None):
    """-> rows of joint158.py. 'new' knows only 4 and 3: a birth at 2 is a birth at 3 plus a cut at the same token, so blocks born at 2 need p and end"""
    o={};g=lambda n:o.setdefault(int(n),{});N=[e for e in order(T) if e[1]=='N'];ph=4
    for e in N:
        w=max(e[2],3)
        if w!=ph: g(e[0])['new']=w;ph=w
    if any(e[2]==2 for e in N):
        assert p is not None and end is not None;q={e[0]:e[2] for e in N};w=4
        for n in grid(p,end): w=q.get(n,w);w==2 and g(n).setdefault('k',[]).append([blk(n)-1,2])
    for e in order(T):
        if e[1]=='S': g(e[0]).setdefault('s',[]).append(sorted(X(h) for h in e[2]))
        elif e[1]=='K': k=g(e[0]).setdefault('k',[]);k[:]=[v for v in k if v[0]!=e[2]]+[[int(e[2]),int(e[3])]]
    return [[n,o[n]] for n in sorted(o)]
# ---------------------------------------------------------------- design
def pairs(n):
    """the four pairs of blocks when n tokens are cached, newest first; age = tokens since the pair's end"""
    c=blk(n);assert c>=2*NAGE,('too few blocks',n,c);a=[c-2,round((c-2)*2/3),round((c-2)/3),0];assert all(x-y>=2 for x,y in zip(a,a[1:])),(n,a);return [([i,i+1],n-128*(i+2)) for i in a]
def forks(t,U,n,role,k):
    """-> [(name, table, info)]; k = running number of the text among those of its role and time"""
    G=U['groups'];S=lambda g:[n,'S',g['heads']];K=lambda b,w:[[n,'K',i,w] for i in P[b][0]];P=pairs(n);o=[];inf=lambda **a:dict(dict(t=n,g=None,b=None,w=None,blocks=None,age=None,freed=0),**a);kf={3:2*(HB[4]-HB[3]),2:2*(HB[4]-HB[2])}
    kv=lambda b,w:dict(b=b,w=w,blocks=P[b][0],age=P[b][1],freed=kf[w]);one=lambda i:(G[i]['name'],[S(G[i])],inf(g=i,freed=G[i]['bytes']));two=lambda i,b:(f'b{b}w3{G[i]["name"]}',[S(G[i])]+K(b,3),inf(**dict(kv(b,3),g=i,freed=G[i]['bytes']+kf[3])))
    for w in(3,2):
        for b in range(NAGE): o.append((f'b{b}w{w}',K(b,w),inf(**kv(b,w))))
    if role=='fit': o+=[one(i) for i in range(len(G))]+[two((2*k+1)%len(G),k%NAGE)]
    else: q=[(8*k+j)%len(G) for j in range(8)];o+=[one(i) for i in q]+[two(i,((8*k+j)//len(G)+i)%NAGE) for j,i in enumerate(q)]      # every (group, age) once a time before any comes twice
    assert len(o)==24;return o
def design():
    """32 texts -> role, time; sorted by task and prompt length, blocks of four get the four cells at random"""
    T=MK.texts();r=np.random.default_rng(SEED);o=sorted(range(32),key=lambda i:(T[i]['meta']['task'],len(T[i]['prompt_ids'])));C=[None]*32;cells=[('fit',0),('fit',1),('test',0),('test',1)];k=collections.Counter()
    for a in range(0,32,4):
        for i,c in zip(o[a:a+4],r.permutation(4)): C[i]=cells[c]
    out=[]
    for i in range(32): role,h=C[i];out.append((T[i],role,h,k[C[i]]));k[C[i]]+=1
    assert set(k.values())=={8};return out
def event(p,h): return -(-(p+TW[h])//128)*128
def rows(x,U,role,h,k,n=None,end=L):
    p=len(x['prompt_ids']);n=n or event(p,h);o=[MK.row(x,'R',end,FAR)];o[0]['meta']['fork']=dict(role=role,h=h,t=n,g=None,b=None)
    for nm,T,i in forks(x,U,n,role,k): y=MK.row(x,'R',end,FAR,'Tab',nm);ledger(T,p,min(n+300,end),U);y['meta'].update(tab=to158(T),table=T,fork=dict(i,role=role,h=h));o.append(y)
    return o
def longrow(x,U,k):
    """own first tokens counted as prompt, up to a multiple of 128 (a finished block at the prompt's end)"""
    q=len(x['prompt_ids']);c=2048-q;y=dict(x,prompt_ids=x['prompt_ids']+x['hist'][:c],hist=x['hist'][c:],group=x['group']+'L');assert len(y['prompt_ids'])==2048;return rows(y,U,'long',2,k,n=2048,end=L)
def spec():
    U=build();json.dump(U,open(UF,'w'));show(U);Z=design();o=sorted(range(32),key=lambda i:len(Z[i][0]['prompt_ids']));tk=n=0
    for i in range(NB): r=[y for j in(o[2*i],o[2*i+1]) for y in rows(Z[j][0],U,*Z[j][1:])];assert len(r)==50;MK.put(f'f158_{i:02d}',r);n+=len(r);tk+=sum(y['n_end'] for y in r)
    F=[z for z in Z if z[1]=='fit'][:2];r=[y for k,z in enumerate(F) for y in longrow(z[0],U,k)];MK.put(f'f158_{NB}',r);tl=sum(y['n_end'] for y in r)
    t=(NB*(750+75)+750*(L-2048)/L+75)/3600;print(f'fork rows {n} + {len(r)} = {n+len(r)}; tokens {tk:,} + {tl:,}; events at cached tokens',sorted({y["meta"]["fork"]["t"] for z in Z for y in rows(z[0],U,*z[1:])[:1]}),'\ncells',collections.Counter((z[1],z[2]) for z in Z))
    print(f'GPU time on an L40S: {NB} batches x 50 rows x 8,192 steps at 750 s + 75 s to load, one of 6,144 steps: {t:.2f} GPU-h (15.5 steps/s with 50 live rows, bd44bJK_00.log; joint158 with crc off is not timed yet). Without f158_{NB}: {NB*825/3600:.2f}')
def show(U):
    print('group memory price  bytes   heads  2/3/4/6 bit   median memory (writes)  p103 price per MB, layers (quartiles)')
    for g in U['groups']: print(f"  {g['name']} {g['mem_band']:6} {g['price_rank']} {g['bytes']:8} {len(g['heads']):4}  {'/'.join(str(v) for v in g['widths'].values()):14} {g['mem']:8.1f} {1e6*g['price']:12.4g}   {np.percentile([h[0] for h in g['heads']],(25,50,75)).tolist()}")
    b=[g['bytes'] for g in U['groups']];print(f"  sum {sum(b)} of {UB-PB}; {min(b)} to {max(b)} B; two KV cuts 4 > 3 {2*(HB[4]-HB[3])} B, 3 > 2 {2*(HB[3]-HB[2])} B; left out {len(U['left_out'])} heads (width 8 stays)")
def test():
    U=build();G=U['groups'];h=[tuple(x) for g in G for x in g['heads']];assert len(h)==len(set(h))==750 and len(h)+len(U['left_out'])==768 and sum(g['bytes'] for g in G)==UB-PB;assert max(g['bytes'] for g in G)-min(g['bytes'] for g in G)<=2*11520
    Z=design();E=collections.Counter();s=collections.Counter()
    for x,role,hh,k in Z:
        r=rows(x,U,role,hh,k);p=len(x['prompt_ids']);assert r[0]['meta']['arm']=='R' and len(r)==25 and len({y['rid'] for y in r})==25
        for y in r[1:]:
            f=y['meta']['fork'];b,_=ledger(y['meta']['table'],p,L,U);b0,_=ledger([],p,L,U);d=b0-b;n=f['t'];assert (d[:n-p-1]==0).all() and (d[n-p-1:]==f['freed']).all() and n-p in range(TW[hh],TW[hh]+128),(y['rid'],d[n-p-3:n-p+2],f)
            s[role,hh,y['meta']['arm']]+=1
            if role=='test' and f['g'] is not None and f['b'] is not None: E[hh,f['g'],f['b']]+=1
    print('units, ledger of every fork row PASS; fit rows per group and time',{s['fit',a,g['name']] for g in G for a in(0,1)},'; test singles per group and time',sorted(s['test',a,g['name']] for g in G for a in(0,1)),'; E2 cells (time, group, age) used',len(E),'of 120, rows',sum(E.values()))
    try: import mk158 as M8
    except Exception as e: print('mk158.py cannot be imported now:',repr(e)[:200]);return
    assert list(M8.W2)==U['width'] and all(M8.FREE[X(h)]==cost(8)-cost(U['width'][X(h)]) for h in [[i//32,i%32] for i in range(768)]);r=np.random.default_rng(0);c=0
    for i in range(300):      # random tables: births at 4, 3, 2; groups and blocks in any order; bytes and widths = mk158.walk
        p=int(r.integers(20,2000));end=p+int(r.integers(300,4000));T=[];b=[4]*blk(p);w=4;g=list(range(15))
        for n in [p]+grid(p,end):
            if n>p:
                if r.random()<.15: w=int(r.integers(2,5));T.append([n,'N',w])
                b.append(w)
            if r.random()<.3 and g: T.append([n,'S',G[g.pop(int(r.integers(len(g))))]['heads']])
            for z in r.permutation(len(b))[:int(r.integers(0,3))]:
                if b[z]>2: b[z]=int(r.integers(2,b[z]));T.append([n,'K',int(z),b[z]])
        a,e=ledger(T,p,end,U);V=M8.walk({n:v for n,v in to158(T,p,end)},p,end);assert e==b and a.tolist()==[V[n][1] for n in range(p+1,end+1)];c+=len(a)
    print('300 random tables through the converter = mk158.walk at',c,'tokens PASS')
if __name__=='__main__': dict(spec=spec,units=lambda:show(build()),test=test)[sys.argv[1]]()
