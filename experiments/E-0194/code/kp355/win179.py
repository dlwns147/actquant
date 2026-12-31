"""kp355/win179.py (step 355) = kp353/win179.py (exact K, V read by the prompt) with two looks for the gate; loaded by kivi355.py only."""
"""kp353/win179.py (step 353) = win179.py with ONE line changed (prompt_att, marked step 353). Made from win179.py; loaded by kivi353.py only.
win179.py (step 179): the exact window of recent KV and the ONE KV code of every arm, both as in the user's KIVICache (search/model/KIVICache.py, kv_rotation.py), put under the drivers of the joint138 / joint144 family by adapt(text). Nothing existing is edited.
With n cached tokens (n % 128 = r):
  K  blocks 0 .. n // 128 - 1 are coded, the newest r tokens (0 to 127) are exact. A block is coded right after the step that wrote its last token
  V  tokens 0 .. n - 129 are coded, the newest 128 are exact. After every step ONE token goes from exact to coded. min / max groups lie inside a token (2 x 128 channels), so its code needs no other token
  The step that writes a token reads it exact, and reads what leaves after it exact too; the next step reads the codes. Prompt: the same at its end; while it is read in pieces of 128, the piece from s on reads K coded below s and V coded below s - 128 (what is stored at n = s)
WHERE THINGS LIE  arena J.ov (BF16 values, as in joint164.py: the ledger holds the true bytes): K blocks coded; V: every token of a finished K block, exact until it leaves, then overwritten by its code. Ring (256 slots): tokens from 128 (n // 128) on, K and V exact.
  So one place in the arena always holds what a reader must see, whatever K and V have stored; the attention kernels take tokens below 128 (n // 128) from the arena, the rest from the ring, and need no second count.
CODE  at 4, 3, 2 bit alike: head dimension Hadamard-rotated (the engine keeps K and V so), KIVI min / max, groups of 128: K along 128 tokens of a channel, V along 128 channels of a token (drv3.fq). No second scale, no signs, so a V token's code needs no other token at any width and is made when the token leaves the window.
  One width down, 4 > 3 and 3 > 2 (lowered()): from the stored codes alone, two neighbouring levels to their middle, then the narrower min / max code of that; the function PM-KVQ's rows had (ref172.py down1), now for all arms. Against the user's fake_quant: same formula; here FP32 arithmetic and min, max kept in BF16, there the model's dtype throughout and max - min as the step (test179.py measures it)
LEDGER  state + WIN + blocks, WIN = 4,194,304 B = 128 tokens of K and V in BF16, always charged whole. Blocks = n // 128 for K AND for V, each whole at its width: V's newest block is unfinished (r tokens) and charged as if full, from the token at which K's block is coded (r = 0: one token before V's first token arrives).
  held(n) = q sum over the 64 K and V heads of (4,096 w + 1,024), q = n // 128: 1,114,112 | 851,968 | 589,824 B a block at 4, 3, 2 bit. Never less than held: V has n - 128 <= 128 q coded tokens, exact K n % 128 <= 127, exact V <= 128. It changes only where n % 128 = 0, so tables keep their tokens. PM-KVQ: + its exact first token (32,768 B), V at the layer's width.
  Not in it: the token being written (32,768 B while the step runs; every cache has it).
SWITCH  KVSIGN = 0 | 1 (env, or 'kvsign' in the head of the spec; both and different: error), one run, all arms: 1 = the basis is D H in place of H. D = +-1 a channel, one pattern a (question group, attention layer, K or V), seeded by these names, the same at every width and all the time a text runs; nothing is stored.
  In place: the prompt's K and V at the join, every new K and V before the ring, the query (K's pattern), the output (V's), the prompt's attention. The patterns lie in one tensor a layer, a row a slot, which the captured graph reads and every prompt fills anew. 0: none of this is installed
KINDS   Tab with units (joint164.py's tables; no block entries, no via3) | PMK (ref172.py: 4 > 3 > 2) (its first token exact and outside K's groups, part of the published method) | SPs static, meta.kvw = 4, 3 or 2 (default 2); joint179u.py: the same with a uniform state
STOP    full(): the next step would finish a K block and the ledger could not hold it: the row ends there (refill179.py), its text stays open; OUT.w179.npz 'full'
CHECKS  with J115_CHK=1: ref179.py recomputes every token of the first W179_ROWS slots (default 3) and layers W179_LAYERS (0,7) by the plain rules above, step by step from the exact values, and is held against what a reader sees; bytes counted token by token against the ledger; attention against dense (driver's kcheck) also between block ends"""
import os,copy,zlib,numpy as np,torch
WIN,BF=4194304,torch.bfloat16
g={}
class S: sign=0;U0=None;pr=None;sg=0;ex={};ref={};look=0;kc=0;moved=0;full={};held=0;eng=None;hook=None;lay=None;DK=None;DV=None
def pattern(group,z,role):
    """[256] +-1 of a question's K or V in attention layer z"""
    return torch.randint(0,2,(256,),generator=torch.Generator().manual_seed(zlib.crc32(repr(('KVSIGN',str(group),int(z),role)).encode())))*2.-1
def setsign(r):
    """slot r gets the patterns of the row that comes in"""
    if S.DK is None: return
    x=g['J'].rows[r]['group']
    for role,D in(('K',S.DK),('V',S.DV)):
        for z in range(8): D[z][r]=pattern(x,z,role).to(D[z])
def flip(c1,r):
    """the prompt's K and V, before the join rotates them"""
    for z,i in enumerate(S.eng.att): y=c1.layers[i];y.keys=y.keys*S.DK[z][r].to(y.keys.dtype);y.values=y.values*S.DV[z][r].to(y.values.dtype)
def signs_on(eng,n):
    """KVSIGN = 1: around the engine's own rotation (it multiplies by H; a sign before it makes D H)"""
    L=g['P'].ArenaLayer;S.U0=S.U0 or L.update;L.update=S.U0;S.DK=S.DV=None
    if not S.sign: return
    S.DK,S.DV=([torch.ones(n,256,device=eng.dev) for _ in range(8)] for _ in 'KV');u0,a0,p0=S.U0,eng.attend,eng.prefill;at={i:z for z,i in enumerate(eng.att)}
    def update(s,k,v,*a,**q): z=at[s.li];m=k.shape[0];return u0(s,k*S.DK[z][:m,None,None].to(k.dtype),v*S.DV[z][:m,None,None].to(v.dtype),*a,**q)
    def attend(module,q,k,v,scaling): z=at[module.layer_idx];m=q.shape[0];o=a0(module,q*S.DK[z][:m,None,None].to(q.dtype),k,v,scaling);return o*S.DV[z][:m,None,None].to(o.dtype)
    def prefill(ids,*a,**q):
        r=S.pr;setsign(r);out=p0(ids,*a,**q)
        if not g['CPUT']: flip(out[0],r)
        return out
    L.update,eng.attend,eng.prefill=update,attend,prefill;print('[w179] KVSIGN 1: KV basis D H, one +-1 pattern a question, layer and role',flush=True)
WR=lambda:(int(os.environ.get('W179_ROWS','3')),[int(x) for x in os.environ.get('W179_LAYERS','0,7').split(',')])
target=staticmethod(lambda n:128*(n//128)).__func__
nv=lambda n:max(0,n-128)
KVB=lambda w:4096*w+1024      # a finished block of one head's K or V
held=lambda q,u:q*sum(map(KVB,u))
sb=lambda L:L.sb if L.j=='Tab' else g.get('US') or g['LS']      # state bytes a row is charged
# ---------------------------------------------------------------- ledgers
def row(Row,G):
    class R9(Row):
        def __init__(s,j,nb,M,p=0,pmk=None,kvw=2):
            assert j in('Tab','SPs','PMK') and kvw in(2,3,4),('no such row under the new window',j,kvw);s.kvw=kvw;s.nc=p;Row.__init__(s,j,nb,M,p,pmk)
        def now(s): return sb(s)+WIN+held(len(s.b),[s.kvw]*64) if s.j=='SPs' else Row.now(s)
        def n2(s): return Row.n2(s) if s.j!='SPs' else len(s.b)*(s.kvw==2)
    return R9
def both(D164,Row,c1,c2,WIN_):
    """joint164.both with the new bytes; every table row is a unit row"""
    U0=D164.unitrow(Row,c1,c2,WIN_)
    class U9(U0):
        def __init__(s,nb,M,p,tab): U0.__init__(s,nb,M,p,tab);assert not s.via3,'via3 is not kept here'
        def now(s): return s.sb+WIN+held(len(s.b),s.u)
    return D164.both(U9,U9)
def vw(L):
    """[8 layers][4 heads]: width at which a V token leaves the window"""
    if L.j=='PMK': return [[w]*4 for w in L.w]
    if L.j=='SPs': return [[L.kvw]*4]*8
    return [[L.u[32+4*l+h] for h in range(4)] for l in range(8)]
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
def code(x,role,w,first=False):
    """values [heads, n, D] coded fresh; first: token 0 of a PMK row is among them (place 0): exact, outside K's groups"""
    if not x.shape[1]: return x
    z=x
    if first: z=x.clone();z[:,0]=0 if role=='V' else z[:,1]
    y=g['FQ'](z.contiguous(),role,w).to(BF)
    if first: y[:,0]=x[:,0]
    return y
def lowered(x,role,w,first=False):
    """stored values of w + 1 bit -> w bit; = down1 of ref172.py"""
    L=2**(w+1)-1;z=x
    if first: z=x.clone();z[:,0]=z[:,1]
    t=(z.transpose(1,2) if role=='K' else z).float();q=t.reshape(*t.shape[:-1],-1,128);lo,hi=q.amin(-1,keepdim=True),q.amax(-1,keepdim=True);u=((hi-lo)/L).clamp_min(1e-10)
    y=((((q-lo)/u).round().clamp(0,L).div(2,rounding_mode='floor')*2+.5)*u+lo).reshape(t.shape);y=code((y.transpose(1,2) if role=='K' else y).to(BF),role,w)
    if first: y[:,0]=x[:,0]
    return y
w0=lambda x:4 if x['meta']['j']!='SPs' else x['meta'].get('kvw',2)      # width while the prompt is read
def join(i,r,role,X,p,j,chk):
    """a prompt's tokens 0 .. 128 (p // 128) - 1 into the arena (ArenaLayer.put_all)"""
    J=g['J'];t=X.shape[1];assert t==128*(p//128);w=w0(J.rows[r]);d=nv(p)
    if role=='K': Y=code(X,'K',w,j=='PMK')
    else: Y=X.clone();Y[:,:d]=code(X[:,:d],'V',w,j=='PMK')
    if getattr(S,'see355',None): S.see355('C',i,role,X,Y,w,d,j)
    g['oput'](i,r,role,0,Y)
    if g['CHK']:
        a,b=WR()
        if r<a and S.eng.att.index(i) in b: S.ex[r,i,role]=X.clone()
    if chk: ok=torch.equal(g['oget'](i,r,role,0,t//128),Y) and (role=='K' or torch.equal(Y[:,d:],X[:,d:]));g['tally'](f'w179 prompt {role}: stored = its codes, exact tail kept',0,ok);ok or J.bad.append(('w179 prompt',r,i,role))
def sdpa(prev):
    """prompt attention in pieces of 128 (chunk169.py) with this window: see top"""
    import torch.nn.functional as F
    def fn(module,q,k,v,mask,scaling=None,**kw):
        CK=g['chunk169'].CK;r=S.pr
        if not CK['on'] or q.shape[2]<=1 or r is None: return prev(module,q,k,v,mask,scaling=scaling,**kw)
        assert q.shape[0]==1 and CK['on']==128;return prompt_att(r,module.layer_idx,q,k,v,scaling)
    def prompt_att(r,i,q,k,v,scaling):
        T,D=q.shape[2:];x=g['J'].rows[r];j,w=x['meta']['j'],w0(x);m=g['EF'].HP.hadamard(D,q.device);one=torch.ones(D,device=q.device);z_=S.eng.att.index(i);dk,dv=(S.DK[z_][r],S.DV[z_][r]) if S.sign else (one,one);rot=lambda z,d:((z.float()*d)@m).to(z.dtype);back=lambda z,d:((z.float()@m.T)*d).to(k.dtype)[None];nq=128*((T-1)//128);o=[];S.sg+=1
        if nq: Kq=k[:,:,:nq];Vq=v[:,:,:max(0,nq-128)]      # step 353: the prompt READS exact K and V, as KIVI's own prefill does; what is STORED for the steps after it is coded as before (join)
        S.kp353=getattr(S,'kp353',0)+1
        for s in range(0,T,128):
            e=min(T,s+128);d=nv(s);kk=torch.cat([Kq[:,:,:s],k[:,:,s:e]],2) if s else k[:,:,:e];vv=torch.cat([Vq[:,:,:d],v[:,:,d:e]],2) if d else v[:,:,:e]
            a=torch.arange(e,device=q.device)[None]<=(s+torch.arange(e-s,device=q.device))[:,None];o.append(F.scaled_dot_product_attention(q[:,:,s:e],kk,vv,attn_mask=a,scale=scaling,enable_gqa=True))
        o=torch.cat(o,2).transpose(1,2).contiguous()
        if getattr(S,'see355',None): S.see355('A',i,x['prompt_ids'],k,v,o)
        return o,None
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
    for w in sorted({w for x in q for l in x[2] for w in l}): Y=torch.where(W==w,code(X.flatten(0,1),'V',w).view(X.shape),Y)
    for a,y in zip(A,Y): a[R,:,T]=y
    S.moved+=len(q)
def new(s,sl,r,k,a1,p,L,chk):
    """K block k is whole: coded from the ring, every head at its width before the events of this token. V: its exact tokens to the arena"""
    assert a1==k+1 and L.nc==128*a1,(r,k,a1,L.nc)
    for z,i in enumerate(s.att):
        y=sl.cache.layers[i];X=y.wk[r][:,p];W=L.wu[4*z:4*z+4] if L.j=='Tab' else [L.w0[z] if L.j=='PMK' else L.kvw]*4;Y=None
        for w in sorted(set(W)): c=code(X,'K',w,L.j=='PMK' and k==0);Y=c if Y is None else torch.where(torch.tensor([v==w for v in W],device=c.device)[:,None,None],c,Y)
        g['oput'](i,r,'K',k,Y);g['oput'](i,r,'V',k,y.wv[r][:,p])
def lower(s,r,role,z,hs,w,chk):
    """heads hs of attention layer z's K or V, everything of it that is coded, one width down to w"""
    J=g['J'];L=J.led[r];m=128*len(L.b) if role=='K' else nv(L.nc)
    if not m: return
    a=g['ova'](s.att[z],role)[r];x=(a[:,:,:m].transpose(1,2) if role=='K' else a[:,:m]).clone();y=lowered(x,role,w,L.j=='PMK');old=a.clone() if chk else None
    for h in hs: a[(h,slice(None),slice(0,m)) if role=='K' else (h,slice(0,m))]=y[h].T if role=='K' else y[h]
    u,v=x[hs,1:].float(),y[hs,1:].float();q=J.pq.setdefault((role,w) if L.j=='PMK' else (L.j,role,w),torch.zeros(3,device=x.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
    if chk:
        for h in hs: old[(h,slice(None),slice(0,m)) if role=='K' else (h,slice(0,m))]=y[h].T if role=='K' else y[h]
        n=0;t=y[hs,1:]      # token 0 of a PMK row is exact
        if role=='V' and t.shape[1]: t=t.reshape(-1,128).sort(-1)[0];n=int((t[:,1:]!=t[:,:-1]).sum(-1).max())+1
        ok=torch.equal(old,a) and n<=2**w;g['tally'](f'w179 {role} to {w} bit: stored = coded values, other heads and exact tokens untouched, levels counted',0,ok);ok or J.bad.append(('w179 lowering',r,role,z,hs,w,n))
def down(s,r,L,chk):
    """a table's entries"""
    for role,l,hs,w in L.ev: lower(s,r,role,l,hs,w,chk)
def halve(s,r,z,w,n,chk):
    """PM-KVQ: layer z to w bit"""
    assert n==len(g['J'].led[r].b)
    for role in 'KV': lower(s,r,role,z,[0,1,2,3],w,chk)
# ---------------------------------------------------------------- checks
def seen(sl,i,r,role,n):
    """[H, n, D] what the next step reads"""
    q=n//128;p=torch.arange(128*q,n,device=g['T'].eng.dev)%256;y=sl.cache.layers[i];return torch.cat([g['oget'](i,r,role,0,q),(y.wk if role=='K' else y.wv)[r][:,p]],1)
def look(s,sl):
    import ref179;J=g['J'];rows,lay=WR();part=False
    for r,L in J.led.items():
        if sl.items[r] is None: continue
        n=L.nc;x=J.rows[r];p=len(x['prompt_ids']);coded=ref179.bytes_coded(x,n);kv=L.now()-sb(L)-WIN;ok=coded<=kv and ref179.bytes_exact(n)<=WIN;S.held=max(S.held,coded/kv if kv else 0);g['tally']('w179 bytes held, counted token by token, <= the ledger',0,ok);ok or J.bad.append(('w179 more held than charged',r,n,coded,kv))
        part|=n%128!=0
        if S.sign and (n-p<3 or n%128==0): ok=all(torch.equal(D[z][r].cpu(),pattern(x['group'],z,o)) for o,D in(('K',S.DK),('V',S.DV)) for z in range(8));g['tally']('w179 KVSIGN: the slot holds the patterns of its own question',0,ok);ok or J.bad.append(('w179 pattern',r,n))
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
                a,(b,m)=seen(sl,i,r,role,n),R.get();ok=torch.equal(a,b) and torch.equal(a[~m],R.E[:,:n][~m]);S.look+=1
                g['tally'](f'w179 {role}: what a reader sees = ref179 token by token, bit for bit',0,ok);ok or J.bad.append(('w179 reference',x['rid'],n,l,role,int((a!=b).sum())))
                S.hook and S.hook(sl,r,n,l,i,role,a,R)
    if part and J.arg and S.kc<30 and J.nst%23==1: S.kc+=1;g['kcheck'](s,sl)
def finish(out):
    J=g['J'];L=[J.led[r] for r in range(len(J.rows))];f=[getattr(l,'fullat',0) for l in L];np.savez(out+'.w179.npz',rids=[x['rid'] for x in J.rows],full=f,win=WIN,kvsign=S.sign,code='hadamard + KIVI min / max, group 128, at 4 3 2 bit',looks=S.look);G=2**30
    if g['CHK'] and not S.look: J.bad.append('w179: never looked')
    print(f'[w179] KVSIGN {S.sign}; window: K n % 128, V 128 tokens; {S.moved} V tokens left it one by one; {S.look} looks at stored values against ref179, attention looked at {S.kc} times between block ends; most held / charged KV {S.held:.4f}; rows ended by full memory {sum(x>0 for x in f)} of {len(f)}',flush=True)
    if g['CPUT']: return
    import joint163m;EF=g['EF'];joint163m.end(out,J);a=EF.MF*32768*J.T2;c=sum(x.numel()*x.element_size() for i in S.eng.att for x in(S.lay[i].ak,S.lay[i].av));m=sorted((int(l.mx) for l in L),reverse=True)[:EF.MF]
    print(f'[w179] memory: torch peak from the decode slice on {torch.cuda.max_memory_allocated()/G:.2f} GiB | ledger: largest row {m[0]} B, the {len(m)} largest rows together {sum(m)/G:.2f} GiB | not packed: KV values lie in BF16 arenas of {a/G:.2f} GiB, engine 3-bit arena (unused) {c/G:.2f}, ring of 256 {EF.MF*2*WIN/G:.2f}',flush=True)
# ---------------------------------------------------------------- into a driver
def bind(G):
    global g;g=G;S.ex.clear();S.ref.clear();S.sign=kvsign(g['SPEC'])
    g.update(down=down,halve=halve)
    if not g['CPUT']: import joint163m;joint163m.start()
def kvsign(spec):
    e,h=os.environ.get('KVSIGN'),spec.get('kvsign');assert e in(None,'','0','1') and h in(None,0,1) and (not e or h is None or int(e)==h),('KVSIGN: env and spec differ',e,h);return int(e or h or 0)
def adapt(s,unit):
    """text of a driver -> the same driver with this window"""
    DR='# ---------------------------------------------------------------- driver\n';CO='# ---------------------------------------------------------------- code\n'
    R=[("WIN,B3=8388608,851968","WIN,B3=4194304,851968"),("tgt=lambda n:(n-128)//128 if n>128 else 0","tgt=lambda n:n//128"),(CO,"import win179 as W9;Row=W9.row(Row,globals())\n"+CO),(DR,"W9.bind(globals())\n"+DR),("print(f'[j107] signed 2-bit code {KSHA};","print(f'[j107] KV code of all widths: rotated KIVI min / max;"),("def install(rows):\n","sdpa=W9.sdpa\ndef install(rows):\n"),
       ("    def pack(s,sl):\n        ev={}\n","    def pack(s,sl):\n        ev={};W9.leave(s,sl)\n"),("%EF.W\n                for role,w in(('K','wk'),('V','wv')):\n","%EF.W;W9.new(s,sl,r,k,a1,p,L,CHK or r==0)\n                for role,w in():\n"),
       ("        assert w==3 and not J.led\n","        assert w==3 and not J.led;return W9.join(s.li,r,role,X,plen[r],j[r],CHK or r==0)\n"),("T.eng=eng;dev=eng.dev;","T.eng=eng;dev=eng.dev;eng._target=W9.target;W9.S.eng=eng;W9.signs_on(eng,len(rows));"),("2*A*H*EF.W*D*2==WIN","A*H*EF.W*D*2==WIN"),
       ("J.sg==(16 if j[r]=='SPs' and (len(ids)-1)//128>1 else 0)","W9.prompt_done(ids)"),("J.sg=0;","J.sg=0;W9.S.pr=r;W9.S.sg=0;"),("M[r],plen[r],rows[r]['meta'].get('pmk'))","M[r],plen[r],rows[r]['meta'].get('pmk'),rows[r]['meta'].get('kvw',2))"),
       ("        if ev and CHK and (J.nk<40","        CHK and W9.look(s,sl)\n        if ev and CHK and (J.nk<40"),("def finish(out):\n","def finish(out):\n    W9.finish(out)\n"),
       ("lens=t([max(0,x-1) for x in n])","lens=t(n)"),("p=torch.arange(d*128,n[r],device=s.dev)%EF.W;k,v=(torch.cat([oget(","p=torch.arange(d*128,n[r]+1,device=s.dev)%EF.W;k,v=(torch.cat([oget(")]      # kcheck asks as the next step does, its own token in the ring (what lies in that slot): at a block's end the ring holds nothing else, and no step ever reads an empty one
    if unit: R+=[("D164.both(D158.tabrow(Row,c1,c2,WIN,HB),D164.unitrow(Row,c1,c2,WIN))","W9.both(D164,Row,c1,c2,WIN)")]
    for a,b in R: assert s.count(a)==1,('win179: not a text of this family',s.count(a),a[:90]);s=s.replace(a,b)
    return s
