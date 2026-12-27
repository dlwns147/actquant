"""mk175.py (host or container; python3): step 175, the window check. Driver joint175.py; texts = the 16 of f164f_00..03 (their rows R); texts, bytes, records: mk157.py, mk158.py (imported; mk158's check is told that F8 may stay equal to R for a while, as mk164.py does; no file edited)
  spec     w175_00, w175_01: 8 texts x 6 rows R F8 W0 W0x W128 W2, forced to 8,192 cached tokens; s175: smoke, 2 texts (prompts 57 and 300) x 8 rows (+ W16, Y16) to 1,200 tokens; s175o: the same rows without the key win, for joint158.py; c175: CPU test, the second text
           F8 = the floor: the state heads that keep 8 bit in the end plan are coded once again, here at the prompt's end, because the W rows change from the first written token on
  check S..  mk158's check; real bytes and tokens = the formulas here at every token; W16, Y16 = R bit for bit; W rows = R before their first coded token; first attention layer's blocks = R's where they come from exact values
  same     R, F8 of s175 on joint175.py = joint158.py, bit for bit
  bytes    the byte walk (no run needed)        read [--dir B]   damage in nats a text over R, floor F8 off, texts resampled 10,000 times, 95 %       test DIR   synthetic records for read
BYTES of recent KV: a token at b bit = 2 roles x 8 layers x 4 heads x (256 b / 8 + 2 groups x (16 bit scale + 16 bit zero point)) = 64 x (32 b + 8): 8,704 at 4 bit, 4,608 at 2; exact 32,768. Token 0 stays exact until its block is made. Counted token by token; slots that are empty are not charged (the present ledger charges the whole window of 256 at every token)
RULE FOR A BLOCK  'late'  = today's, (n - 128) // 128 finished blocks at n cached tokens: what joint175.py runs, 128 to 255 recent tokens
                  'early' = n // 128: a block is made as soon as its 128 tokens are there, 0 to 127 recent tokens. Only without an exact window; NOT what the GPU rows test: with blocks at 2 bit the newest tokens then lie at 2 bit too
CONVERSION  one KV unit (K or V of one head and layer) at a time: its 128 tokens decoded to BF16 = 65,536 B + its new code (at most 9,472 B at 2 bit) beside the old codes of all units, which go only then; peak at the token at which a block is made. Today's ledger charges no such workspace for its own lowerings, so both margins are printed"""
import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
if 'mk158' not in sys.modules:
    import types;_f=os.path.join(HERE,'mk158.py');_s=open(_f).read();_a="if c<e and not k[c:";assert _s.count(_a)==1;_m=types.ModuleType('mk158');_m.__file__=_f;sys.modules['mk158']=_m;exec(compile(_s.replace(_a,"if c<e and arm(x)!='F8' and not k[c:"),_f,'exec'),_m.__dict__)
import mk158 as M8
MK,WIN,UB,FAR,HB,blk,rd,put=M8.MK,M8.WIN,M8.UB,M8.FAR,M8.HB,M8.blk,M8.rd,M8.put;E8=[x for x in M8.ALL if M8.W2[x]==8];L=8192
W=dict(W0=(0,4,'stored'),W0x=(0,4,'exact'),W128=(128,4,'stored'),W2=(0,2,'stored'),W16=(0,16,'stored'),Y16=(128,16,'exact'));MAIN=('R','F8','W0','W0x','W128','W2');SM=MAIN+('W16','Y16')
tok=lambda b:64*(32*b+8) if b<16 else 32768
def recent(n,p,keep,b,early=False):
    """(blocks, exact tokens, coded tokens) at n cached tokens; keep None = exact window of 256"""
    t=n//128 if early else blk(n);d=128*t;c=0 if keep is None else max(0,n-keep-max(1,d));return t,n-d-c,c
def real(n,p,keep,b,wb,early=False): t,e,c=recent(n,p,keep,b,early);return UB+e*tok(16)+(c*tok(b) if c else 0)+t*HB[wb]
def row(x,a,end,plain=False):
    if a=='F8': return M8.tab(x,a,{len(x['prompt_ids']):dict(s=[E8])},end,FAR)
    r=MK.row(x,'R',end,FAR,'HkR',a);a!='R' and not plain and r['meta'].update(win=dict(zip(('keep','b','src'),W[a])));return r
def texts():
    T=[x for i in range(4) for x in rd(f'f164f_{i:02d}')['rows'] if x['meta']['arm']=='R'];assert len({x['group'] for x in T})==16 and all(len(x['prompt_ids'])+len(x['hist'])==L+1 and len(x['prompt_ids'])<=256 for x in T);return T
def spec():
    T=texts();print(len(E8),'state heads in F8; prompts',[len(x['prompt_ids']) for x in T])
    for i in(0,1): put(f'w175_{i:02d}',[row(x,a,L) for x in T[i::2] for a in MAIN])
    X=MK.texts()[:2];h=X[1]['prompt_ids']+X[1]['hist'];X[1]=dict(X[1],prompt_ids=h[:300],hist=h[300:]);put('s175',[row(x,a,1200) for x in X for a in SM]);put('s175o',[row(x,a,1200,True) for x in X for a in SM]);put('c175',[row(X[1],a,1200) for a in SM])
def arrs(n): o=M8.E+n+'.jsonl.';import numpy as np;return tuple(dict(np.load(o+k+'.npz').items()) for k in('r157','j107','w175'))
def check(n):
    import numpy as np;M8.check(n);X=rd(n)['rows'];z,q,w=arrs(n);bad=[];t=0;N={};ref={x['group']:r for r,x in enumerate(X) if x['meta']['arm']=='R'};assert w['rids'].tolist()==[x['rid'] for x in X] and w['look']>0
    for r,x in enumerate(X):
        a=x['meta']['arm'];p=len(x['prompt_ids']);la=int(q['last'][r]);i=ref[x['group']];k,b,src=W.get(a,(None,4,''));assert x['meta'].get('win')==(dict(keep=k,b=b,src=src) if a in W else None);say=lambda *v:bad.append((x['rid'],*v));t+=la-p
        for m in range(p+1,la+1):
            if w['by'][r,m]!=real(m,p,k,b,4) or tuple(w['nb'][r,m])!=recent(m,p,k,b)[1:]: say('real bytes',m,int(w['by'][r,m]),real(m,p,k,b,4));break
        s=slice(p-1,la);same=lambda c:all(np.array_equal(z[v][r,c],z[v][i,c]) for v in('lp','lp1','top1','te')) and not z['kl'][r,c].any();u,v=w['crc'][r],w['crc'][i];B=slice(blk(p),blk(la))
        if a in('W16','Y16'): (same(s) and np.array_equal(z['crc'][r],z['crc'][i])) or say('16 bit is not R bit for bit')
        elif a in W: f=max(p,k+1);same(slice(p-1,f)) or say('differs from R before a token is coded',f);z['kl'][r,f:f+64].max()>1e-9 or say('is still R')
        if a in W: eq=(u[B]==v[B]).mean(0);N.setdefault(a,[]).append(eq);((src=='exact' or b>=16) and eq.min()<1 or src=='stored' and b<16 and eq[0]>.5) and say('blocks of the first attention layer',eq.tolist());g=w['err'][r,:,0];((b<16)==bool((g>0).all()) and (b<16 or not g.any())) or say('error of the token code',g.tolist())
    print(n,'real bytes and recent tokens = formula at all',t,'row-tokens; share of the first attention layer\'s blocks [K, V] equal to R\'s',{a:np.mean(v,0).round(3).tolist() for a,v in N.items()},'(1 = made from the same exact values); W rows = R until a token is coded'+('; 16 bit = R bit for bit' if 'W16' in N else '')+':','FAIL '+str(bad[:6]) if bad else 'PASS');assert not bad
def same():
    import numpy as np;g=lambda n,k:dict(np.load(M8.E+n+'.jsonl.'+k+'.npz').items());X=rd('s175')['rows'];a,b,q,y=g('s175','r157'),g('s175o','r157'),g('s175','j107'),g('s175o','j107');bad=N=0;assert a['crc'].ndim==3
    for r,x in enumerate(X):
        if x['meta']['arm'] not in('R','F8'): continue
        o=[k for k in('lp','lp1','top1','te','kl','crc') if not np.array_equal(a[k][r],b[k][r],equal_nan=k!='crc' and k!='top1')]+['ledger']*(not np.array_equal(q['ledger'][r],y['ledger'][r]));N+=1;bad+=bool(o);print(x['rid'],'on joint175.py = joint158.py: log p, KL, stored state and KV, bytes','FAIL '+str(o) if o else 'the same bit for bit PASS')
    assert N==4 and not bad
def walk():
    import numpy as np;tv=lambda n,early:n//128 if early else np.maximum(0,(n-128)//128)
    def rv(n,keep,b,early,old=0):
        """real() for many n; old = 1: at n, before the newest block is made"""
        t=tv(n,early)-old;d=128*t;c=0*n if keep is None else np.maximum(0,n-keep-np.maximum(1,d));return UB+(n-d-c)*tok(16)+c*tok(b)+t*HB[2]
    print('BYTE WALK: whole 8-bit state',UB,'B, completed blocks at 2 bit =',HB[2],'B, caps meta.M, every token to the limit prompt + n_end. Margin = M - bytes at the worst token, lowest and highest over the items; short = tokens over the cap, median over items; first = earliest token over the cap');C75=65536+9472
    for a,nm in(('bd44aJK','N4'),('bd49bJA','N8'),('bd44cJK','N16')):
        import glob;S={}
        for f in sorted(glob.glob(MK.R+a+'_[0-9]*.json')):
            for x in json.load(open(f))['rows']: k=(x['meta']['M'],len(x['prompt_ids']),x['meta']['last']);assert k[2]==k[1]+x['n_end'];S[k]=S.get(k,0)+1
        T=sum(S.values());print(f'{nm} ({a}): {T} items, {len(S)} prompt lengths {min(k[1] for k in S)} to {max(k[1] for k in S)}, cap {min(k[0] for k in S)} to {max(k[0] for k in S)}, limit {min(k[2]-k[1] for k in S)} written tokens')
        for lab,keep,b,early in(('window 256 exact, counted by token',None,4,False),('window 128, rest 4 bit, late',128,4,False),('window 128, rest 2 bit, late',128,2,False),('no window, 4 bit, late',0,4,False),('no window, 3 bit, late',0,3,False),('no window, 2 bit, late',0,2,False),('no window, 4 bit, early',0,4,True),('no window, 3 bit, early',0,3,True),('no window, 2 bit, early',0,2,True)):
            fit=fw=0;ms=[];mw=[];sh=[];first=[]
            for (M,p,e),c in S.items():
                n=np.arange(p+1,e+1);v=M-rv(n,keep,b,early);o=np.nonzero(v<0)[0];g=n[(n%128==0)&(tv(n,early)>tv(n-1,early))];z=int(min(v.min(),(M-rv(g,keep,b,early,1)-C75).min()));m=int(v.min());fit+=c*(m>=0);fw+=c*(z>=0);ms.append(m);mw.append(z);sh+=[len(o)]*c;first+=[int(u)+1 for u in o[:1]];y=n[(7*p)%len(n)::997];assert [int(q) for q in rv(y,keep,b,early)]==[real(int(q),p,keep,b,2,early) for q in y]
            print(f'  {lab:36} fits {fit:3}/{T}, margin {min(ms):>11,} to {max(ms):>11,} | with conversion {fw:3}/{T}, {min(mw):>11,} to {max(mw):>11,} | short {sorted(sh)[len(sh)//2]:5} tokens, first after {min(first) if first else "-"} written')
BINS=((0,512),(512,1024),(1024,2048),(2048,4096),(4096,L))
def read(B,nb=10000):
    import numpy as np;D={};arms=MAIN
    for n in('w175_00','w175_01'):
        X=rd(n)['rows'];z=np.load(os.path.join(B,n+'.jsonl.r157.npz'));assert z['rids'].tolist()==[x['rid'] for x in X]
        for r,x in enumerate(X): p=len(x['prompt_ids']);v=z['kl'][r,p:p-1+x['n_end']].astype(float);assert np.isfinite(v).all();D.setdefault(x['group'],{})[x['meta']['arm']]=v
    G=sorted(D);assert len(G)==16 and all(set(D[g])==set(arms) for g in G);r=np.random.default_rng(175);I=np.concatenate([np.arange(16)[None],r.integers(0,16,(nb,16))]);S=lambda a,u,v:np.array([D[g][a][u:v].sum() for g in G])
    def ci(d): m=d[I].mean(1);l,h=np.percentile(m[1:],(2.5,97.5));return f'{m[0]:+.3f} [{l:+.3f}, {h:+.3f}] ({int((d>0).sum())}/16)'
    print('nats a text over R, mean of 16 texts [95 %, texts resampled] (texts above 0). F8 = floor, not taken off; the others minus F8 of the same text')
    for nm,u,v in(('first 2,048 tokens',0,2048),('whole text',0,L)):
        f=S('F8',u,v);print(f' {nm}: F8 {ci(f)}');[print(f'   {a:5} {ci(S(a,u,v)-f)}   raw {S(a,u,v).mean():.3f}') for a in arms[2:]];[print(f'   {t}: {ci(S(a,u,v)-S(b,u,v))}') for t,a,b in(('W0 - W0x = K blocks rounded twice','W0','W0x'),('W0 - W128 = the newest 128 tokens coded','W0','W128'),('W2 - W0 = 2 instead of 4 bit','W2','W0'))]
    print(' by position of the read (written tokens), nats per 1,000 tokens, minus F8');[print(f'   {u:5} to {v:5}: F8 {1000*np.mean([D[g]["F8"][u:v].mean() for g in G]):.3f} | '+' | '.join(f'{a} '+ci(np.array([1000*(D[g][a][u:v]-D[g]['F8'][u:v]).mean() for g in G])) for a in arms[2:])) for u,v in BINS]
def test(B):
    """truth: F8 1 nat, W0 = +.8, W0x = +.5, W128 = +.1, W2 = +4 nats a text over the whole text, text factor and noise"""
    import numpy as np;r=np.random.default_rng(1)
    for n in('w175_00','w175_01'):
        X=rd(n)['rows'];kl=np.full((len(X),L+1),np.nan);f={}
        for i,x in enumerate(X): a=x['meta']['arm'];p=len(x['prompt_ids']);e=p-1+x['n_end'];c=f.setdefault(x['group'],np.exp(r.normal(0,.3)));kl[i,p-1:e]=0;y=dict(R=0,F8=1,W0=1.8,W0x=1.5,W128=1.1,W2=5)[a];kl[i,p:e]=c*y*r.exponential(1,e-p)/(e-p)
        np.savez(os.path.join(B,n+'.jsonl.r157.npz'),kl=kl,rids=[x['rid'] for x in X])
    read(B,2000)
def main(w,v):
    if w=='check':
        bad=0
        for n in v:
            try: M8.check(n) if n=='s175o' else check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'CHECK FAIL',str(e)[:600]);bad=1
        sys.exit(bad)
    if w in('read','test'): return read(v[v.index('--dir')+1] if '--dir' in v else M8.E) if w=='read' else test(v[0])
    dict(spec=spec,same=same,bytes=walk)[w]()
if __name__=='__main__':
    try: main(sys.argv[1],sys.argv[2:])
    except AssertionError as e: print('FAIL',str(e)[:600]);sys.exit(1)
