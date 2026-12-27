"""win179.py (step 179): the exact window of recent KV as in the user's KIVICache (search/model/KIVICache.py; port E-0092 kvq.py), put under the drivers of the joint138 / joint144 family by adapt(text). Nothing existing is edited.
With n cached tokens (n % 128 = r):
  K  blocks 0 .. n // 128 - 1 are coded, the newest r tokens (0 to 127) are exact. A block is coded right after the step that wrote its last token
  V  tokens 0 .. n - 129 are coded, the newest 128 are exact. After every step ONE token goes from exact to coded. min / max groups lie inside a token (2 x 128 channels), so its code needs no other token
  The step that writes a token reads it exact, and reads what leaves after it exact too; the next step reads the codes. Prompt: the same at its end; while it is read in pieces of 128, the piece from s on reads K coded below s and V coded below s - 128 (what is stored at n = s)
WHERE THINGS LIE  arena J.ov (BF16 values, as in joint164.py: the ledger holds the true bytes): K blocks coded; V: every token of a finished K block, exact until it leaves, then overwritten by its code. Ring (256 slots): tokens from 128 (n // 128) on, K and V exact.
  So one place in the arena always holds what a reader must see, whatever K and V have stored; the attention kernels take tokens below 128 (n // 128) from the arena, the rest from the ring, and need no second count.
SIGNED 2-BIT V NEEDS ITS BLOCK: its scale a channel (KVarN balancing) comes from all 128 tokens, and so does 3 > 2 (slope one on that scale). A token alone cannot have this code. RULE: a V head at 2 bit codes each token at 3 bit when it leaves the window (KIVI min / max, no block needed) and turns the block
  into the signed code (3 > 2 as any other block) when its 128th token has left. So the exact tokens are the reference's at every n; only the width of the newest, unfinished V block is 3 in place of 2. 4 > 3 and all of PM-KVQ's codes (plain min / max at 4, 3, 2) are per token: no exception there. K blocks are always whole.
LEDGER  state + WIN + blocks, WIN = 4,194,304 B = 128 tokens of K and V in BF16, always charged whole. Blocks = n // 128 for K AND for V, each whole at its width: V's newest block is unfinished (r tokens) and charged as if full, from the token at which K's block is coded (r = 0: one token before V's first token arrives); at 2 bit that one V block is charged at 3 bit.
  held(n) = q sum K(w) + (q - 1) sum V(w) + sum V(max(w, 3)), q = n // 128. Never less than held: V has n - 128 <= 128 q coded tokens, exact K n % 128 <= 127, exact V <= 128. It changes only where n % 128 = 0, so tables keep their tokens. PM-KVQ: + its exact first token (32,768 B), V at the layer's width.
  Not in it: the token being written (32,768 B while the step runs; every cache has it), sign patterns, as before.
KINDS   Tab with units (joint164.py's tables; no block entries, no via3) | PMK (ref172.py: 4 > 3 > 2) | SPs static, meta.kvw = 4, 3 or 2 (default 2)
STOP    full(): the next step would finish a K block and the ledger could not hold it: the row ends there (refill179.py), its text stays open; OUT.w179.npz 'full'
CHECKS  with J115_CHK=1: ref179.py recomputes every token of the first W179_ROWS slots (default 3) and layers W179_LAYERS (0,7) by the plain rules above, step by step from the exact values, and is held against what a reader sees; bytes counted token by token against the ledger; attention against dense (driver's kcheck) also between block ends"""
import os,copy,numpy as np,torch
WIN,BF=4194304,torch.bfloat16
g={}
class S: pr=None;sg=0;ex={};ref={};look=0;kc=0;moved=0;full={};held=0;eng=None;hook=None;lay=None
WR=lambda:(int(os.environ.get('W179_ROWS','3')),[int(x) for x in os.environ.get('W179_LAYERS','0,7').split(',')])
target=staticmethod(lambda n:128*(n//128)).__func__
nv=lambda n:max(0,n-128)
KVB=lambda role,w:17408 if w==4 else 13312 if w==3 else dict(K=9472,V=9216)[role]
def held(q,uk,uv): return q*sum(KVB('K',w) for w in uk)+(q-1)*sum(KVB('V',w) for w in uv)+sum(KVB('V',max(3,w)) for w in uv) if q else 0
# ---------------------------------------------------------------- ledgers
def row(Row,G):
    class R9(Row):
        def __init__(s,j,nb,M,p=0,pmk=None,kvw=2):
            assert j in('Tab','SPs','PMK') and kvw in(2,3,4),('no such row under the new window',j,kvw);s.kvw=kvw;s.nc=p;Row.__init__(s,j,nb,M,p,pmk)
        def now(s): return G['LS']+WIN+held(len(s.b),[s.kvw]*32,[s.kvw]*32) if s.j=='SPs' else Row.now(s)
        def n2(s): return Row.n2(s) if s.j!='SPs' else len(s.b)*(s.kvw==2)
    return R9
def both(D164,Row,c1,c2,WIN_):
    """joint164.both with the new bytes; every table row is a unit row"""
    U0=D164.unitrow(Row,c1,c2,WIN_)
    class U9(U0):
        def __init__(s,nb,M,p,tab): U0.__init__(s,nb,M,p,tab);assert not s.via3,'via3 is not kept here'
        def now(s): return s.sb+WIN+held(len(s.b),s.u[:32],s.u[32:])
    return D164.both(U9,U9)
def vw(L,old=False):
    """[8 layers][4 heads]: width at which a V token leaves the window"""
    if L.j=='PMK': return [[w]*4 for w in L.w]
    if L.j=='SPs': return [[max(3,L.kvw)]*4]*8
    u=L.wu if old else L.u;return [[max(3,u[32+4*l+h]) for h in range(4)] for l in range(8)]
def full(sl,r):
    """would the next step bring row r over its memory"""
    L=g['J'].led[r];n=int(sl.lens[r])+1
    if n%128: return False
    X=copy.deepcopy(L)
    try: X.add(n//128-len(X.b),n)
    except AssertionError:
        if L.j!='PMK': raise      # a fault of the table, not of the memory
        X=None
    if X is not None and X.now()<=X.M: return False
    L.fullat=n-1;print(f'[w179] row {r} {g["J"].rows[r]["rid"]}: memory full, ends with {n-1} cached tokens; ledger {L.now()} of {L.M}, the next block does not fit',flush=True);return True
# ---------------------------------------------------------------- codes
def vtok(x,w,first=False):
    """V tokens [.., n, D], each coded alone; first: token 0 of the row is among them (place 0) and stays exact"""
    y=g['FQ'](x.contiguous(),'V',w).to(BF)
    if first: y[...,0,:]=x[...,0,:]
    return y
def keys(r,i,role,a,b): return [g['key'](r,i,role,q) for q in range(a,b)]
def signed(X,role,ks,slope):
    """blocks [H, 128 n, D] -> signed 2-bit values"""
    H,D=X.shape[0],X.shape[2];return g['enc'](X.reshape(H,-1,128,D).transpose(0,1),role,ks,g['slope1f'] if slope else None).transpose(0,1).reshape(X.shape)
def kcode(r,i,X,b,w,j):
    if j=='PMK': return g['pm0'](X,'K',w,b==0).to(BF)
    return signed(X,'K',keys(r,i,'K',b,b+X.shape[1]//128),False) if w==2 else g['FQ'](X,'K',w).to(BF)
def vcode(r,i,X,w,j):
    """V tokens 0 .. n - 1 of a prompt as they are stored: signed blocks where they are whole, by way of 3 bit"""
    if not X.shape[1]: return X
    if j=='PMK': return vtok(X,w,True)
    y=vtok(X,max(3,w));c=X.shape[1]//128
    if w==2 and c: y[:,:128*c]=signed(y[:,:128*c],'V',keys(r,i,'V',0,c),True)
    return y
w0=lambda x:4 if x['meta']['j']!='SPs' else x['meta'].get('kvw',2)      # width while the prompt is read
def join(i,r,role,X,p,j,chk):
    """a prompt's tokens 0 .. 128 (p // 128) - 1 into the arena (ArenaLayer.put_all)"""
    J=g['J'];t=X.shape[1];assert t==128*(p//128);w=w0(J.rows[r]);d=nv(p)
    if role=='K': Y=kcode(r,i,X,0,w,j)
    else: Y=X.clone();Y[:,:d]=vcode(r,i,X[:,:d],w,j)
    g['oput'](i,r,role,0,Y)
    if g['CHK']:
        a,b=WR()
        if r<a and S.eng.att.index(i) in b: S.ex[r,i,role]=X.clone()
        if j=='Tab':
            for b in range(t//128 if role=='K' else d//128): J.sh[r,i,role,b]=Y[:,128*b:128*b+128].clone()
    if chk: ok=torch.equal(g['oget'](i,r,role,0,t//128),Y) and (role=='K' or torch.equal(Y[:,d:],X[:,d:]));g['tally'](f'w179 prompt {role}: stored = its codes, exact tail kept',0,ok);ok or J.bad.append(('w179 prompt',r,i,role))
def sdpa(prev):
    """prompt attention in pieces of 128 (chunk169.py) with this window: see top"""
    import torch.nn.functional as F
    def fn(module,q,k,v,mask,scaling=None,**kw):
        CK=g['chunk169'].CK;r=S.pr
        if not CK['on'] or q.shape[2]<=1 or r is None: return prev(module,q,k,v,mask,scaling=scaling,**kw)
        assert q.shape[0]==1 and CK['on']==128;return prompt_att(r,module.layer_idx,q,k,v,scaling)
    def prompt_att(r,i,q,k,v,scaling):
        T,D=q.shape[2:];x=g['J'].rows[r];j,w=x['meta']['j'],w0(x);m=g['EF'].HP.hadamard(D,q.device);rot=lambda z:(z.float()@m).to(z.dtype);back=lambda z:(z.float()@m.T).to(k.dtype)[None];nq=128*((T-1)//128);o=[];S.sg+=1
        if nq: Kq=back(kcode(r,i,rot(k[0,:,:nq]),0,w,j));Vq=back(vcode(r,i,rot(v[0,:,:nq-128]),w,j))
        for s in range(0,T,128):
            e=min(T,s+128);d=nv(s);kk=torch.cat([Kq[:,:,:s],k[:,:,s:e]],2) if s else k[:,:,:e];vv=torch.cat([Vq[:,:,:d],v[:,:,d:e]],2) if d else v[:,:,:e]
            a=torch.arange(e,device=q.device)[None]<=(s+torch.arange(e-s,device=q.device))[:,None];o.append(F.scaled_dot_product_attention(q[:,:,s:e],kk,vv,attn_mask=a,scale=scaling,enable_gqa=True))
        return torch.cat(o,2).transpose(1,2).contiguous(),None
    fn.att=prompt_att;return fn
def prompt_done(ids): n=S.sg;S.pr=None;S.sg=0;return n==8 or len(ids)==1
# ---------------------------------------------------------------- after a step
def leave(s,sl):
    """the V token that has just become the 129th newest is coded, all rows, layers and heads at once"""
    J=g['J'];q=[];S.lay=sl.cache.layers
    for r,L in J.led.items():
        if sl.items[r] is None: continue
        n=L.nc=int(sl.lens[r]);n>128 and not(L.j=='PMK' and n==129) and q.append((r,n-129,vw(L)))
    if not q: return
    R,T=(torch.tensor([x[k] for x in q],device=s.dev) for k in(0,1));W=torch.tensor([x[2] for x in q],device=s.dev).transpose(0,1)[...,None];A=[g['ova'](i,'V') for i in s.att];X=torch.stack([a[R,:,T] for a in A]);Y=X
    for w in sorted({w for x in q for l in x[2] for w in l}): Y=torch.where(W==w,vtok(X.flatten(0,1),w).view(X.shape),Y)
    for a,y in zip(A,Y): a[R,:,T]=y
    S.moved+=len(q)
def new(s,sl,r,k,a1,p,L,chk):
    """K block k is whole: coded from the ring. V: its exact tokens to the arena; V block k - 1 has lost its last exact token"""
    J=g['J'];assert a1==k+1 and L.nc==128*a1,(r,k,a1,L.nc);Ly=[sl.cache.layers[i] for i in s.att];X=[y.wk[r][:,p] for y in Ly]
    if L.j=='Tab': g['unew'](s,r,'K',k,X,L,chk)
    elif L.j=='SPs' and L.kvw==2: g['write'](s.att,r,'K',k,torch.stack(X),chk,'window',k)
    else: [g['oput'](i,r,'K',k,kcode(r,i,x,k,L.w0[z] if L.j=='PMK' else L.kvw,L.j)) for z,(i,x) in enumerate(zip(s.att,X))]
    for i,y in zip(s.att,Ly): g['oput'](i,r,'V',k,y.wv[r][:,p])
    if not k or L.j=='PMK': return
    if g['CHK']:
        for i in s.att: J.sh[r,i,'V',k-1]=g['oget'](i,r,'V',k-1,k).clone()
    for l in range(8):
        h=[h for h in range(4) if (L.kvw if L.j=='SPs' else L.wu[32+4*l+h])==2];h and g['udown'](s,r,'V',l,h,2,k-1,k,chk)
def down(s,r,L,chk):
    """a table's entries: K heads all blocks; V heads all coded tokens, but 2 bit only for whole blocks (the unfinished one stays at 3)"""
    d=nv(L.nc);c=d//128
    for role,l,hs,w in L.ev:
        g['udown'](s,r,role,l,hs,w,0,len(L.b) if role=='K' else c,chk)
        if role=='V' and w==3 and d>128*c:
            x=g['ova'](s.att[l],'V')[r];y=g['FQ'](g['MG'](x[hs,128*c:d],'V'),'V',3).to(BF);x[hs,128*c:d]=y
            if chk: ok=torch.equal(g['ova'](s.att[l],'V')[r][hs,128*c:d],y);g['tally']('w179 4 > 3 bit of an unfinished V block: stored = coded values',0,ok);ok or g['J'].bad.append(('w179 unfinished V block',r,l,hs))
def halve(s,r,z,w,n,chk):
    """PM-KVQ: layer z to w bit; K n blocks, V its coded tokens"""
    J=g['J'];i=s.att[z]
    for role,m in(('K',128*n),('V',nv(J.led[r].nc))):
        if not m: continue
        a=g['ova'](i,role)[r];x=(a[:,:,:m].transpose(1,2) if role=='K' else a[:,:m]).clone();y=g['down1'](x,role,w).to(BF);a[(slice(None),slice(None),slice(0,m)) if role=='K' else (slice(None),slice(0,m))]=y.transpose(1,2) if role=='K' else y
        u,v=x[:,1:].float(),y[:,1:].float();q=J.pq.setdefault((role,w),torch.zeros(3,device=x.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
# ---------------------------------------------------------------- checks
def seen(sl,i,r,role,n):
    """[H, n, D] what the next step reads"""
    q=n//128;p=torch.arange(128*q,n,device=g['T'].eng.dev)%256;y=sl.cache.layers[i];return torch.cat([g['oget'](i,r,role,0,q),(y.wk if role=='K' else y.wv)[r][:,p]],1)
def look(s,sl):
    import ref179;J=g['J'];rows,lay=WR();part=False
    for r,L in J.led.items():
        if sl.items[r] is None: continue
        n=L.nc;x=J.rows[r];p=len(x['prompt_ids']);coded=ref179.bytes_coded(x,n);kv=L.now()-(L.sb if L.j=='Tab' else g['LS'])-WIN;ok=coded<=kv and ref179.bytes_exact(n)<=WIN;S.held=max(S.held,coded/kv if kv else 0);g['tally']('w179 bytes held, counted token by token, <= the ledger',0,ok);ok or J.bad.append(('w179 more held than charged',r,n,coded,kv))
        part|=n%128!=0
        if r>=rows: continue
        near=n-p<4 or n%128 in(0,1,2,63,127) or n in ref179.AT
        for l in lay:
            i=s.att[l]
            for role in 'KV':
                k=(x['rid'],l,role);y=sl.cache.layers[i];w=y.wk if role=='K' else y.wv
                if k not in S.ref:
                    [S.ref.pop(q) for q in list(S.ref) if q[1:]==k[1:] and q[0] not in {J.rows[a]['rid'] for a,t in enumerate(sl.items) if t is not None}];t=128*(p//128);E=w[r][:,torch.arange(t,p,device=s.dev)%256];E=torch.cat([S.ex.pop((r,i,role)),E],1) if t else E.clone();S.ref[k]=ref179.Ref(g,x,l,i,role,E)
                R=S.ref[k];R.step(w[r][:,(n-1)%256]);assert R.n==n,(R.n,n)
                if not near: continue
                a,(b,m,sg)=seen(sl,i,r,role,n),R.get();e=float(g['rel'](a[sg],b[sg])) if sg.any() else 0.;ok=torch.equal(a[~sg],b[~sg]) and e<4e-3 and torch.equal(a[~m],R.E[:,:n][~m]);S.look+=1
                g['tally'](f'w179 {role}: what a reader sees = ref179 token by token, exact and min / max codes bit for bit; signed code',e,ok);ok or J.bad.append(('w179 reference',x['rid'],n,l,role,e,int((a[~sg]!=b[~sg]).sum())))
                S.hook and S.hook(sl,r,n,l,i,role,a,R)
    if part and J.arg and S.kc<30 and J.nst%23==1: S.kc+=1;g['kcheck'](s,sl)
def finish(out):
    J=g['J'];L=[J.led[r] for r in range(len(J.rows))];f=[getattr(l,'fullat',0) for l in L];np.savez(out+'.w179.npz',rids=[x['rid'] for x in J.rows],full=f,win=WIN,looks=S.look);G=2**30
    if g['CHK'] and not S.look: J.bad.append('w179: never looked')
    print(f'[w179] window: K n % 128, V 128 tokens; {S.moved} V tokens left it one by one; {S.look} looks at stored values against ref179, attention looked at {S.kc} times between block ends; most held / charged KV {S.held:.4f}; rows ended by full memory {sum(x>0 for x in f)} of {len(f)}',flush=True)
    if g['CPUT']: return
    import joint163m;EF=g['EF'];joint163m.end(out,J);a=EF.MF*32768*J.T2;c=sum(x.numel()*x.element_size() for i in S.eng.att for x in(S.lay[i].ak,S.lay[i].av));m=sorted((int(l.mx) for l in L),reverse=True)[:EF.MF]
    print(f'[w179] memory: torch peak from the decode slice on {torch.cuda.max_memory_allocated()/G:.2f} GiB | ledger: largest row {m[0]} B, the {len(m)} largest rows together {sum(m)/G:.2f} GiB | not packed: KV values lie in BF16 arenas of {a/G:.2f} GiB, engine 3-bit arena (unused) {c/G:.2f}, ring of 256 {EF.MF*2*WIN/G:.2f}',flush=True)
# ---------------------------------------------------------------- into a driver
def bind(G):
    global g;g=G;S.ex.clear();S.ref.clear()
    if 'MG' not in g: d=g['_d'];exec(d[d.index('def merge3('):d.index('def slope1(')],g['_n']);g['MG']=g['_n']['merge3']
    g.update(down=down,halve=halve)
    if not g['CPUT']: import joint163m;joint163m.start()
def adapt(s,unit):
    """text of a driver -> the same driver with this window"""
    import joint164;DR='# ---------------------------------------------------------------- driver\n';CO='# ---------------------------------------------------------------- code\n'
    R=[("WIN,B3=8388608,851968","WIN,B3=4194304,851968"),("tgt=lambda n:(n-128)//128 if n>128 else 0","tgt=lambda n:n//128"),(CO,"import win179 as W9;Row=W9.row(Row,globals())\n"+CO),(DR,("" if unit else joint164.CODE)+"W9.bind(globals())\n"+DR),("def install(rows):\n","sdpa=W9.sdpa\ndef install(rows):\n"),
       ("    def pack(s,sl):\n        ev={}\n","    def pack(s,sl):\n        ev={};W9.leave(s,sl)\n"),("%EF.W\n                for role,w in(('K','wk'),('V','wv')):\n","%EF.W;W9.new(s,sl,r,k,a1,p,L,CHK or r==0)\n                for role,w in():\n"),
       ("        assert w==3 and not J.led\n","        assert w==3 and not J.led;return W9.join(s.li,r,role,X,plen[r],j[r],CHK or r==0)\n"),("T.eng=eng;dev=eng.dev;","T.eng=eng;dev=eng.dev;eng._target=W9.target;W9.S.eng=eng;"),("2*A*H*EF.W*D*2==WIN","A*H*EF.W*D*2==WIN"),
       ("J.sg==(16 if j[r]=='SPs' and (len(ids)-1)//128>1 else 0)","W9.prompt_done(ids)"),("J.sg=0;","J.sg=0;W9.S.pr=r;W9.S.sg=0;"),("M[r],plen[r],rows[r]['meta'].get('pmk'))","M[r],plen[r],rows[r]['meta'].get('pmk'),rows[r]['meta'].get('kvw',2))"),
       ("        if ev and CHK and (J.nk<40","        CHK and W9.look(s,sl)\n        if ev and CHK and (J.nk<40"),("def finish(out):\n","def finish(out):\n    W9.finish(out)\n"),
       ("lens=t([max(0,x-1) for x in n])","lens=t(n)"),("p=torch.arange(d*128,n[r],device=s.dev)%EF.W;k,v=(torch.cat([oget(","p=torch.arange(d*128,n[r]+1,device=s.dev)%EF.W;k,v=(torch.cat([oget(")]      # kcheck asks as the next step does, its own token in the ring (what lies in that slot): at a block's end the ring holds nothing else, and no step ever reads an empty one
    if unit: R+=[("D164.both(D158.tabrow(Row,c1,c2,WIN,HB),D164.unitrow(Row,c1,c2,WIN))","W9.both(D164,Row,c1,c2,WIN)")]
    for a,b in R: assert s.count(a)==1,('win179: not a text of this family',s.count(a),a[:90]);s=s.replace(a,b)
    return s
