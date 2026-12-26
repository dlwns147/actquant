"""joint140r.py = joint140h.py (copy) + HKr (arm R): the ledger, widths, codes and moments of HKs; only WHICH block of the width in turn is lowered differs: not the oldest but the one with the least price = sum over the 8 layers of (attention mass) x (relative squared error of this step on its stored K + that on V).
  mass = share of the attention of a generated token on the block, mean over 16 heads and all tokens since the last block came in, then averaged over blocks of time with decay .9; measured in the step itself on the stored keys. A block is a candidate once it has been read for one whole interval (128 tokens); if there is none, the oldest new one.
  Published in kind (Geodesia-KV 2608.23599, RDKV 2605.08317): a rival, not a method of ours. OUT.reads.npz: mass a row, event, layer, block; every lowering [row, cached tokens, block, width]
joint140h.py = E-0194/code/joint138.py (copied by track kv 12-27 for E-0194 step 140, not edited there; every other module still comes from E-0194/code) + a width a BLOCK:
  HKs  (arm H) all KV at 4 bit (KIVI min / max, group 128, no token kept apart, as LzO's 3 bit); when a new block does not fit the oldest 4-bit block goes to 3 bit (E-0195 drv3.merge3: neighbouring levels to their middle, in the 3-bit format, slope one), when none is left at 4
       the oldest 3-bit block to 2 bit = LzO's signed code with slope one, from the stored values. A new block comes in at 4 bit, once no 4-bit block is left at 3 bit = LzO from there on. The prompt is read at 4 bit (LzO: 3). HX1017 state from the first prompt token
  Values of every width lie in the second arena in BF16; true bytes are in the ledger. pw of these rows = [blocks at 4, at 3, at 2 bit, 0 ..]
joint138.py = joint123.py (copied; its docstring holds for SPs, LzO, LzD, exact rows) + the two arms of step 138 it lacked. joint123.py is not edited.
  LzJ  (arm J, joint) KV as LzO (3-bit KIVI, oldest block to signed 2 bit when a new one does not fit), state as joint107.py's LzK: exact FP16 state from the first prompt token, charged 25,165,824 B; when every stored block is 2 bit and nothing fits, the state is converted once
       (last write rounded to FP16, replay104.narrow, then rsr + compensation) and the freed bytes take new blocks at 3 bit, lowered again when full. The block whose arrival forces the conversion is itself stored at 2 bit (joint107's policy)
  PMK  (arm P, PM-KVQ 2505.18610 as published; codec = E-0195 drv3.fq, byte table = drv3.PB, both taken from its source, hash pinned) HX1017 state from the first prompt token as SPs. meta.pmk = {fin: [2 | 4 a layer], nb: stored blocks at the horizon}: every layer owns nb x (bytes of a block at its final width);
       new blocks come in at the layer's width, then the whole layer is halved in place (16 > 8 > 4 > 2, min / max codes of the stored values, group 128, ends kept) while it is over that memory. Prompt attention unquantized (the prompt is at 16 bit; a prompt that would not fit at 16 bit is refused).
       Exact: the first TOKEN (paper; drv3 kept the first 128) = 32,768 B, outside the K groups' min / max, and the engine's window (charged 8,388,608 B as in every arm). Stored values lie in the second arena in BF16, so the 16-bit stage is really 16 bit (drv3: 8-bit container)
  OUT.j107.npz also: state (LzJ: cached tokens at the conversion, -1 never; else the prompt), pw [row, cached tokens, layer] widths of PMK rows. n2 of a PMK row = its blocks once all layers are at 2 bit, else 0.
  spec 'xb' (with 'smoke': 1 only) = bytes charged for the FP16 state, so that a short text passes every stage.
usage: joint138.py --spec S --out O  |  joint138.py cpu138J | cpu138P (needs specs/s138J.json, s138P.json)"""
import os,sys,json,types,hashlib,inspect,zlib,importlib.util,numpy as np
CPUT=sys.argv[1:2]!=[] and sys.argv[1][:6]=='cpu138';CPS='s138'+sys.argv[1][6:] if CPUT else ''
if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='6'
DH=os.path.dirname(os.path.abspath(__file__));D0=os.path.normpath(os.path.join(DH,'..','..','E-0194','code'));sys.path[:]=[p for p in sys.path if os.path.abspath(p or '.') not in(D0,DH)]
import torch
import score98 as S8     # the engine's; E-0194/code has a scorer of the same name, so it is loaded before this folder is on the path
assert hasattr(S8,'stage_of'),S8.__file__
sys.path.append(D0)
import replay104 as R
import engine98f as EF,engine98i as EI,engine93hq as Q,packed98 as P,chunk169,attn126c as AC,engine98t as ET,engine98j as EJ
C,BN,BR,T,d170=R.C,R.BN,R.BR,R.T,R.d170
_s=importlib.util.spec_from_file_location('kvarn195',os.path.join(D0,'..','..','E-0195','code','kvarn.py'));kvarn=importlib.util.module_from_spec(_s);_s.loader.exec_module(kvarn)
KSHA=hashlib.sha256(''.join(inspect.getsource(f) for f in(kvarn.imb,kvarn.varn,kvarn.codec,kvarn.signed)).encode()).hexdigest()[:16];PIN='ff3d8756cefc06fd';assert KSHA==PIN,('E-0195/code/kvarn.py was edited',KSHA)
SPEC=json.load(open(os.path.join(R.SD,CPS+'.json') if CPUT else sys.argv[sys.argv.index('--spec')+1]))
WIN,B3=8388608,851968;D,H,BF=256,4,torch.bfloat16
B2=8*sum(H*(D*128*2//8+2*x) for x in(2*D+128,2*128+D));assert B2==598016      # K: rows = channels, V: rows = tokens
PB=SPEC['pb'];CVT=SPEC.get('cvt','slope');CHK=os.environ.get('J115_CHK')=='1';ARMS=('SPs','LzO','LzD','LzJ','PMK','HKs','HKr');HK=('HKs','HKr');DEC=.9;LS=SPEC.get('ledger_state',PB);XB,XF=SPEC.get('xb',25165824),50331648;assert XB==25165824 or SPEC.get('smoke');NEVER=1<<30      # bytes the ledger charges for the state; the exact state at FP16, at FP32
tgt=lambda n:(n-128)//128 if n>128 else 0
_d=open(os.path.join(D0,'..','..','E-0195','code','drv3.py')).read();_f=_d[_d.index('def fq('):_d.index('ST = {}')];_b=_d[_d.index('PQ = {}; PB = {'):];_b=_b[:_b.index('#')];_n=dict(torch=torch,Q=Q);exec(_f+_b,_n);FQ,PQB=_n['fq'],_n['PB'];DSHA=hashlib.sha256((_f+_b).encode()).hexdigest()[:16];assert DSHA=='6456ad4932b9a834',('E-0195/code/drv3.py fq / PB were edited',DSHA)
_m=_d[_d.index('def merge3('):_d.index('def slope1(')];exec(_m,_n);MG=_n['merge3'];MSHA=hashlib.sha256(_m.encode()).hexdigest()[:16];T1=2*8*H*D*2;assert T1==32768 and all(PQB[w]==H*2*(128*D*w//8+(2*D*2 if w<16 else 0)) for w in PQB),PQB      # first token, K + V, 8 layers, 16 bit; a block of one layer: codes + two 16-bit ends a group of 128
HB=lambda j,w:{4:8*PQB[4],3:B3,2:B2}[w]      # bytes of a block of all 8 layers at width w
class Row:
    """ledger of one row: b = width of every block (0 = dropped), a = number of leading blocks that are 2 bit or dropped, slot = block at each place of the second arena, np = blocks with prompt tokens"""
    def __init__(s,j,nb,M,p=0,pmk=None):
        s.j,s.M,s.np=j,M,-(-p//128);s.x=j=='LzJ';s.sx=None;s.pm=pmk;s.w=[16]*8;s.w0=s.w;s.ev=[];s.log=[];assert (j=='PMK')==bool(pmk) and (not pmk or len(pmk['fin'])==8 and nb*PQB[16]<=min(PQB[f] for f in pmk['fin'])*pmk['nb']),('the prompt does not fit at 16 bit',nb,pmk)
        s.all=j in('SPs','PMK')+HK;s.h=j in HK;s.ph=4;s.b=[4 if s.h else 2 if s.all else 3]*nb;s.a=nb if s.all else 0;s.slot=list(range(s.a));s.nd=0;s.first=s.fd=None;s.mx=s.now()
    def n2(s): return s.b.count(2) if s.h else len(s.slot) if s.j!='PMK' or max(s.w)==2 else 0
    def now(s): return LS+WIN+sum(HB(s.j,w) for w in s.b) if s.h else LS+WIN+T1+len(s.b)*sum(PQB[w] for w in s.w) if s.j=='PMK' else (XB if s.x else LS)+WIN+sum({3:B3,2:B2,0:0}[w] for w in s.b)
    def add(s,k,n):
        """-> blocks dropped now"""
        s.b+=[s.ph if s.h else 2 if s.all else 3]*k;q=[];s.wn=s.ph
        if s.all: s.slot+=range(s.a,s.a+k);s.a+=k
        if s.h:
            s.ev=[]
            while s.now()>s.M:
                w=4 if 4 in s.b else 3;assert w in s.b,('does not fit',n,s.now(),s.M);c=[z for z in range(len(s.b)-k) if s.b[z]==w] if s.j=='HKr' else [];z=c[int(np.argmin(s.price(c,w)))] if c else s.b.index(w);s.b[z]=w-1;s.ev.append((z,w-1));s.log.append((n,z,w-1))
            if s.ev and 4 not in s.b: s.ph=3
            s.first=s.first or (n if 2 in s.b else None);return q
        if s.j=='PMK':
            s.w0=list(s.w);s.ev=[]
            for z,f in enumerate(s.pm['fin']):
                while len(s.b)*PQB[s.w[z]]>PQB[f]*s.pm['nb']: s.w[z]//=2;assert s.w[z]>=f,('over the memory at the final width',n,z);s.ev.append((z,s.w[z]));s.log.append((n,z,s.w[z]))
            s.first=s.first or (n if s.n2() else None);return q
        while not s.all and s.now()>s.M:
            if s.a<len(s.b): s.b[s.a]=2;s.slot.append(s.a);s.a+=1;continue
            if s.x: s.x=False;s.sx=n;continue
            assert s.j=='LzD',('does not fit',n,s.now(),s.M);z=next((i for i in range(s.np,len(s.b)-1) if s.b[i]),None);assert z is not None and not q and k==1,('nothing to drop',n,s.now(),s.M)
            s.b[z]=0;s.slot[s.slot.index(z)]=s.slot[-1];s.slot.pop();s.nd+=1;q.append(z);s.fd=s.fd or n
        if s.a and s.first is None: s.first=n
        return q
# ---------------------------------------------------------------- code
def signs(key,dev): return (torch.randint(0,2,(1,1,1,D),generator=torch.Generator().manual_seed(zlib.crc32(repr(key).encode())))*2-1).float().to(dev)      # = kvarn.signed's
def slope1f(x,role):
    """E-0195 drv3.slope1f: KVarN of stored values, row scale and offset changed so that the slope of each row on what was stored is 1"""
    h,n,D=x.shape;t=x.float().reshape(-1,128,D);t=t.transpose(1,2) if role=='K' else t;b,sc,sr=kvarn.varn(t);lo,hi=b.amin(2,keepdim=True),b.amax(2,keepdim=True)
    s=((hi-lo)/3).clamp_min(1e-10);q=((b-lo)/s).round().clamp(0,3);f=lambda z:z.half().float();c=f(sc);u=q*(s*sr)+lo*sr;m=u.mean(2,keepdim=True);ct=lambda z:z-z.mean(2,keepdim=True);T=ct(t);g=lambda z:(ct(z)*T).sum(2,keepdim=True)
    a=((g(t)-g(m*c))/g((u-m)*c).clamp_min(1e-10)).clamp(.5,2.);y=(q*f(a*s*sr)+f(a*lo*sr+(1-a)*m))*c;return (y.transpose(1,2) if role=='K' else y).reshape(h,n,D).to(x.dtype)
def enc(X,role,keys,f=None):
    """X [units, heads, 128, D], one key a unit -> values of the signed code, BF16; f = kvarn.codec: kvarn.signed for all units at once"""
    u,h=X.shape[:2];hm=EF.HP.hadamard(D,X.device).float();d=torch.cat([signs(k,X.device) for k in keys]);r=lambda x:((x.float()@hm)*d)@hm;return r((f or kvarn.codec)(r(X).reshape(u*h,128,D),role).reshape(u,h,128,D)).to(BF)
def direct(X,role,keys):
    y=torch.cat([kvarn.signed(x,role,key=k)[None] for x,k in zip(X.to(BF),keys)]);kvarn.ONE.clear();return y
# ---------------------------------------------------------------- the two arenas. [heads, n, D] outside
class J: ms=None;tc={};rt={};tr=[];er={};led={};rows=[];ks=None;by=None;n2=None;bad=[];chk=0;last={};ov={};a2=None;dr=None;nd=None;ex=[];gone={};nkd=0;T2=0;cur=None;sg=0;pw=None;sh={};pq={};hmax=0.;nst=0;arg={};ck={};nk=0
key=lambda r,li,role,b:(J.rows[r]['group'],li,role,b)
def ova(li,role): x=J.ov[li]['KV'.index(role)];return x.view(BF).view(x.shape[0],H,*((D,J.T2) if role=='K' else (J.T2,D)))
def oput(li,r,role,b,Y): x=ova(li,role)[r];s=slice(b*128,b*128+Y.shape[1]);x[(slice(None),slice(None),s) if role=='K' else (slice(None),s)]=Y.transpose(1,2) if role=='K' else Y
def oget(li,r,role,a,b): x=ova(li,role)[r];s=slice(a*128,b*128);return x[:,:,s].transpose(1,2) if role=='K' else x[:,s]
def view(Ly,r,role,a,b):
    """codes, max, min of slots [a, b) as views of the 3-bit arena"""
    c,mx,mn=Ly.view(r,role,3,Ly.Tcap);return (c[:,:,a*12:b*12],mx[:,:,a:b],mn[:,:,a:b]) if role=='K' else (c[:,a*128:b*128],mx[:,a*128:b*128],mn[:,a*128:b*128])
def get3(Ly,r,role,a,b):
    if a==b: return torch.zeros(H,0,D,dtype=BF,device=Ly.wk.device)
    c,mx,mn=view(Ly,r,role,a,b);x=Q.qunpack(c.contiguous(),mx.contiguous(),mn.contiguous(),3);return x.transpose(1,2) if role=='K' else x
def tally(n,e,ok=None):
    k=J.ck.setdefault(n,[0,0.,0]);k[0]+=1;k[1]=max(k[1],float(e));k[2]+=bool(ok)
rel=lambda x,y:(x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-30)
def write(att,r,role,b,X,chk,what,at=None):
    """X [layers, heads, 128 n, D] exact -> blocks b .. of the second arena (from place at on; None: b), coded by kvarn.signed"""
    at=b if at is None else at;n=X.shape[2]//128;U=X.reshape(len(att),H,n,128,D).transpose(1,2).flatten(0,1);ks=[key(r,i,role,b+q) for i in att for q in range(n)];Y=enc(U,role,ks).reshape(len(att),n,H,128,D)
    for z,i in enumerate(att): oput(i,r,role,at,Y[z].transpose(0,1).flatten(1,2))
    if chk:
        W=direct(U,role,ks);G=torch.cat([oget(i,r,role,at+q,at+q+1)[None] for i in att for q in range(n)]);e=rel(G,W);tally(f'{what} {role}: stored = kvarn.signed of the exact block',e,torch.equal(G,W));tally(f'{what} {role}: error of the code against the exact block',rel(G,U))
        if not e<.02: J.bad.append(('signed code',what,r,role,b,float(e)))
def lower(s,sl,r,a0,a1,off,chk):
    """blocks [a0, a1), 3 bit at slots a0 - off .., to signed 2 bit"""
    n=a1-a0
    for z,role in enumerate('KV'):
        X=torch.stack([get3(sl.cache.layers[i],r,role,a0-off,a1-off) for i in s.att]).reshape(len(s.att),H,n,128,D).transpose(1,2).flatten(0,1);ks=[key(r,i,role,a0+q) for i in s.att for q in range(n)];Y=enc(X,role,ks,slope1f if CVT=='slope' else None)
        for q,i in enumerate(s.att): oput(i,r,role,a0,Y[q*n:q*n+n].transpose(0,1).flatten(1,2))
        ax=2 if role=='K' else 3;c=lambda x:x.float()-x.float().mean(ax,keepdim=True);o=lambda y:torch.stack([(y.float()-X.float()).square().sum(),(c(y)*c(X)).sum(),c(X).square().sum()]);J.ks[r,z,0]+=o(Y)
        if chk:
            W=direct(X,role,ks);J.ks[r,z,1]+=o(W);G=torch.cat([oget(i,r,role,a0+q,a0+q+1)[None] for i in s.att for q in range(n)]);tally(f'3 -> 2 bit {role}: stored = coded values',rel(G,Y),torch.equal(G,Y));tally(f'3 -> 2 bit {role}: distance from kvarn.signed of the same values (slope one)',rel(G,W))
            if not torch.equal(G,Y): J.bad.append(('3 -> 2 bit',r,role,a0))
def pm0(X,role,w,first):
    """PM-KVQ's rounding of stored values [heads, n, D]; first = X starts at token 0, which stays exact and out of the K groups' min / max"""
    if w>=16 or not first: return FQ(X,role,w)
    Z=X.clone();Z[:,0]=Z[:,1];y=FQ(Z,role,w);y[:,0]=X[:,0];return y
def pmput(r,i,role,b,X,w,chk):
    """new blocks b .. from exact values at width w"""
    y=pm0(X,role,w,b==0);oput(i,r,role,b,y)
    if chk: ok=torch.equal(oget(i,r,role,b,b+X.shape[1]//128),y);tally(f'PMK new block {role} at {w} bit: stored = drv3.fq of the exact block',0,ok);ok or J.bad.append(('PMK new block',r,i,role,b))
    if CHK: z=J.sh.get((r,i,role));J.sh[r,i,role]=y.clone() if z is None else torch.cat([z,y],1);assert J.sh[r,i,role].shape[1]==128*b+X.shape[1]
def hput(r,i,role,b,X,w,chk):
    """blocks b .. of an HK row from exact values at width w (4 or 3)"""
    y=FQ(X,role,w).to(BF);oput(i,r,role,b,y)
    if chk: ok=torch.equal(oget(i,r,role,b,b+X.shape[1]//128),y);tally(f'HK new block {role} at {w} bit: stored = drv3.fq of the exact block',rel(y,X),ok);ok or J.bad.append(('HK new block',r,i,role,b))
    if CHK:
        for q in range(X.shape[1]//128): assert (r,i,role,b+q) not in J.sh;J.sh[r,i,role,b+q]=y[:,q*128:q*128+128].clone()
def hdown(s,r,b,w,chk):
    """block b of an HK row, all layers, to width w from its stored values"""
    j=J.led[r].j;sg=w==2
    for role in 'KV':
        X=torch.stack([oget(i,r,role,b,b+1) for i in s.att]).clone();ks=[key(r,i,role,b) for i in s.att];Y=enc(X,role,ks,slope1f if CVT=='slope' else None) if sg else torch.stack([FQ(MG(x,role),role,w).to(BF) for x in X])
        nb=lambda:torch.stack([oget(i,r,role,b+d,b+d+1) for i in s.att for d in(-1,1) if 0<=b+d<len(J.led[r].slot)]) if len(J.led[r].slot)>1 else torch.zeros(1);n0=nb().clone() if chk else None
        for i,y in zip(s.att,Y): oput(i,r,role,b,y)
        J.er.pop((r,b,w),None)
        u,v=X.float(),Y.float();q=J.pq.setdefault((j,role,w),torch.zeros(3,device=X.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
        if CHK:
            ok=all(torch.equal(x,J.sh[r,i,role,b]) for i,x in zip(s.att,X));tally(f'HK stored {role} before a lowering = what was written last',0,ok);ok or J.bad.append(('HK chain',r,role,b))
            for i,y in zip(s.att,Y): J.sh[r,i,role,b]=y.clone()
        if chk:
            G=torch.stack([oget(i,r,role,b,b+1) for i in s.att]);ok=torch.equal(G,Y);tally(f'HK block to {w} bit {role}: stored = coded values, neighbours untouched',rel(G,X),ok and torch.equal(n0,nb()));ok&=torch.equal(n0,nb())
            if sg: e=rel(G,direct(X,role,ks));tally(f'HK 3 -> 2 bit {role}: distance from kvarn.signed of the same values (slope one)',e);ok&=bool(e<.5)
            else: t=G.transpose(2,3) if role=='K' else G;t=t.reshape(-1,128).sort(-1)[0];ok&=int((t[:,1:]!=t[:,:-1]).sum(-1).max())+1<=2**w
            ok or J.bad.append(('HK lowering',r,role,b,w))
def reads(s,r,L,n):
    """before a new block comes in: the mass since the last one into the running mean, and the price function"""
    u=len(L.b);t=n-J.tc[r];J.tc[r]=n
    if u:
        m=torch.stack([J.ms[i][r,:u] for i in s.att]).double().cpu().numpy()/t
        for i in s.att: J.ms[i][r]=0
        assert np.isfinite(m).all() and (m>=0).all() and (m.sum(1)<=1.001).all(),('attention mass',r,n,m.sum(1));o=J.rt.get(r);J.rt[r]=m.copy()
        if o is not None: v=o.shape[1];J.rt[r][:,:v]=DEC*o+(1-DEC)*m[:,:v]
        J.tr.append((r,n,m.astype(np.float32)))
    def price(c,w):
        d=[z for z in c if (r,z,w) not in J.er]
        if d:
            e=0
            for role in 'KV':
                X=torch.stack([oget(i,r,role,z,z+1) for z in d for i in s.att]);ks=[key(r,i,role,z) for z in d for i in s.att];Y=enc(X,role,ks,slope1f if CVT=='slope' else None) if w==3 else FQ(MG(X.reshape(-1,128,D),role),role,3).reshape(X.shape);X=X.float();e=e+(Y.float()-X).square().sum((1,2,3))/X.square().sum((1,2,3))
            for z,x in zip(d,e.reshape(len(d),-1).double().cpu().numpy()): J.er[r,z,w]=x
        return [float((J.rt[r][:,z]*J.er[r,z,w]).sum()) for z in c]
    L.price=price
def halve(s,r,z,w,n,chk):
    """layer z of row r, all n blocks, to width w from its stored values"""
    i=s.att[z]
    for role in 'KV':
        x=oget(i,r,role,0,n).clone();y=pm0(x,role,w,True);oput(i,r,role,0,y);u,v=x[:,1:].float(),y[:,1:].float();q=J.pq.setdefault((role,w),torch.zeros(3,device=x.device,dtype=torch.float64));q+=torch.stack([(u-v).square().sum(),(u*v).sum(),u.square().sum()])
        if CHK: ok=torch.equal(x,J.sh[r,i,role]);tally(f'PMK stored {role} before a halving = the chain of drv3.fq since the exact blocks',0,ok);J.sh[r,i,role]=y.clone();ok or J.bad.append(('PMK chain',r,i,role,n))
        if chk:
            g=oget(i,r,role,0,n);t=g[:,128:];t=t.transpose(1,2) if role=='K' else t;ok=torch.equal(g,y) and torch.equal(g[:,0],x[:,0]);lv=0
            if n>1: t=t.reshape(-1,128)[::37].sort(-1)[0];lv=int((t[:,1:]!=t[:,:-1]).sum(-1).max())+1
            tally(f'PMK halved to {w} bit {role}: stored = drv3.fq of the stored values, first token kept',0,ok);ok&=lv<=2**w;ok or J.bad.append(('PMK halving',r,i,role,n,w,lv))
def pack3(s,sl,r,n0,n1,a0,a1,chk):
    """after the engine wrote new blocks at their own numbers: blocks a1 .. n1 to slots 0 .. ; before, an old block was at its number - a0"""
    sg=[(x,y,z) for x,y,z in((a1-a0,n0-a0,0),(max(n0,a1),n1,max(n0,a1)-a1)) if y>x and x!=z];m=n1-a1      # slots [x, y) -> z ..
    if not sg: return
    for i in s.att:
        Ly=sl.cache.layers[i]
        for role in 'KV':
            old=[u.clone() for u in view(Ly,r,role,a1-a0,n0-a0)] if chk and n0>a1 else None
            for x,y,z in sg:
                for u,v in zip(view(Ly,r,role,z,z+y-x),[u.clone() for u in view(Ly,r,role,x,y)]): u.copy_(v)
            if old:
                ok=all(torch.equal(u,v) for u,v in zip(old,view(Ly,r,role,0,n0-a1)));tally('older 3-bit blocks after the move = before, bytes',0,ok);ok or J.bad.append(('3-bit bytes moved',r,i,role,n1))
            if chk:      # the newest block against the 3-bit code of the exact window
                p=torch.arange(n1*128-128,n1*128,device=s.dev)%EF.W;X=(Ly.wk if role=='K' else Ly.wv)[r][:,p];w=Q.qpack((X.transpose(1,2) if role=='K' else X).contiguous(),3);g=view(Ly,r,role,m-1,m);ok=all(torch.equal(x.contiguous().reshape(-1),y.reshape(-1)) for x,y in zip(g,w));tally('newest 3-bit block after the move = its code, bytes',0,ok)
                if not ok: J.bad.append(('3-bit bytes',r,i,role,n1))
# ---------------------------------------------------------------- attention = attn126c.attend_arena_c on both arenas
def k_split(qf,ak,av,meta,done,MO,LO,OO,sc,nst,nsp): AC.mod().attn_split_launch(qf,ak.view(torch.int32),av.view(torch.int32),meta,torch.empty(0,dtype=torch.int32,device=qf.device),done,MO,LO,OO,ak.shape[1]//4,av.shape[1]//4,float(sc),*[float(EF._INV[b]) for b in(2,3,4,8)],nst,H,nsp,AC.NWARP)
def k_ring(qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp): ET._attn_ring_t[(qf.shape[0]*H,nrp)](qf,Ly.wk,Ly.wv,done,lens,MO,LO,OO,float(sc),nsp,nst,NKV=H,D=D,R=4,RP=16,BT=32,WR=EF.W,PART=EJ.RING_PART,PREC=ET.PREC,num_warps=4,num_stages=1,enable_fp_fusion=False)
def k_merge(MO,LO,OO,done,out,nsp,nst,nrp,SPL): EJ._attn_merge_j[(out.shape[0]*H,)](MO,LO,OO,done,out,nsp,nst,NRP=nrp,NKV=H,D=D,R=4,RP=16,SPL=SPL,num_warps=4,enable_fp_fusion=False)
KN=dict(split=k_split,ring=k_ring,merge=k_merge)
def attend(qr,Ly,meta,done,lens,sc,nsp_in,cnt=True):
    N,Hh,_=qr.shape;dev=qr.device;assert (Hh,_,Ly.nkv,EJ.KVG,Ly.wk.shape[2])==(16,D,H,128,256) and getattr(Ly,'ph',None) is None;J.arg[Ly.li]=(sc,nsp_in);SPL=512*AC.NWARP;nsp=(nsp_in*EF.SPLIT+SPL-1)//SPL;nrp=EF.W//EJ.RING_PART;nst=nsp+nrp;qf=qr.contiguous()
    a2=torch.minimum(J.a2[:N],done);d3=(done-a2-J.dr[:N]).clamp_min(0);new=lambda k,*s:torch.empty(N*H*k*16,*s,device=dev,dtype=torch.float32);MO,LO,OO=new(nst),new(nst),new(nst,D);KN['split'](qf,Ly.ak,Ly.av,meta,d3,MO,LO,OO,sc,nst,nsp);KN['ring'](qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp);out=torch.empty(N,Hh,D,device=dev,dtype=torch.float32);KN['merge'](MO,LO,OO,d3,out,nsp,nst,nrp,SPL)
    ns2=(J.T2+SPL-1)//SPL;M2,L2,O2=new(ns2),new(ns2),new(ns2,D);k2,v2=J.ov[Ly.li];KN['split'](qf,k2[:N],v2[:N],J.meta2[:N],a2,M2,L2,O2,sc,ns2,ns2)      # a part past the end is not written: masked below
    at=torch.arange(nst,device=dev);ok=lambda d,k:(at[:k][None]*SPL<d[:,None]).repeat_interleave(H,0)[...,None];v=ok(d3,nst)|(at>=nsp)[None,:,None];w=ok(a2,ns2);f=lambda x,k:x.view(N*H,k,16,*x.shape[1:])[:,:,:4]
    inf=float('-inf');m=torch.where(v,f(MO,nst),inf);n=torch.where(w,f(M2,ns2),inf);X=torch.maximum(m.amax(1),n.amax(1));l3=((m-X[:,None]).exp()*torch.where(v,f(LO,nst),0.)).sum(1);e=(n-X[:,None]).exp();l2=(e*torch.where(w,f(L2,ns2),0.)).sum(1);o2=(e[...,None]*torch.where(w[...,None],f(O2,ns2),0.)).sum(1)
    if J.ms is not None and cnt:      # share of each token of the second arena in the softmax, summed over a block, mean over heads
        k=k2[:N].view(BF).view(N,H,D,J.T2);p=(torch.stack([qf.view(N,H,4,D)[:,h].float()@k[:,h].float() for h in range(H)],1)*sc-X.view(N,H,4,1)).clamp(max=0).exp()/(l3+l2).view(N,H,4,1);J.ms[Ly.li][:N].add_(torch.nan_to_num(p.view(N,16,-1,128).sum(-1).mean(1),nan=0.,posinf=0.))
    y=(out.view(N*H,4,D)*l3[...,None]+o2)/(l3+l2)[...,None];return torch.where((a2>0)[:,None,None],y.reshape(N,Hh,D),out)
def kcheck(s,sl):
    """the kernels on what is stored now, queries = the last keys of the window with noise: against a dense softmax in torch, and rows without 2-bit blocks against the engine's own function"""
    N=len(sl.items);live=[r for r in range(N) if sl.items[r] is not None];n=[int(sl.lens[r]) if sl.items[r] is not None else 0 for r in range(N)];t=lambda x:torch.tensor(x,device=s.dev);done=t([sl.done.get(r,0) if n[r] else 0 for r in range(N)]);lens=t([max(0,x-1) for x in n]);g=torch.Generator(device=s.dev).manual_seed(115)
    for a,i in enumerate(s.att):
        Ly=sl.cache.layers[i];sc,nsp=J.arg[i];q=torch.stack([Ly.wk[r][:,[(n[r]-1-k)%EF.W for k in range(4)]].float().reshape(16,D) for r in range(N)]);q=q+q.std((1,2),keepdim=True)*.3*torch.randn(q.shape,generator=g,device=s.dev);meta=sl.meta_h[a].to(s.dev);old=J.ms[i].clone() if J.ms is not None else None;old is not None and J.ms[i].zero_();o=attend(q,Ly,meta,done,lens,sc,nsp);dm=J.ms[i].clone() if old is not None else None;old is not None and J.ms[i].copy_(old);z=[r for r in live if int(J.a2[r])==0]
        if z: ok=torch.equal(J.f0(q,Ly,meta,done,lens,sc,nsp)[z],o[z]);tally('attention of rows without a 2-bit block = the engine, bits',0,ok);ok or J.bad.append(('attention without 2-bit blocks',i,z))
        for r in live:
            d,b,u=int(done[r])//128,int(J.a2[r])//128,int(J.dr[r])//128;p=torch.arange(d*128,n[r],device=s.dev)%EF.W;k,v=(torch.cat([oget(i,r,ro,0,b).float(),get3(Ly,r,ro,0,d-b-u).float(),w[r][:,p].float()],1) for ro,w in(('K',Ly.wk),('V',Ly.wv)));pw_=torch.softmax(q[r].view(H,4,D)@k.transpose(1,2)*sc,-1);y=(pw_@v).reshape(16,D);e=rel(o[r],y);tally('attention against dense torch, rows '+('with' if b else 'without')+' 2-bit blocks',e)
            if not e<.02: J.bad.append(('attention',i,r,float(e)))
            if dm is not None and b:
                h=pw_[...,:b*128].reshape(16,b,128).sum(-1).mean(0);e=(dm[r,:b]-h).abs().sum()/h.sum();tally('attention mass of the blocks against dense torch',e)
                if not e<.05: J.bad.append(('mass',i,r,float(e)))
            if u:      # all blocks in the order of the text, dropped ones from their copies
                L=J.led[r];pl={b_:z_ for z_,b_ in enumerate(L.slot)};assert u==L.nd and d==len(L.b)==L.a;k,v=(torch.cat([(J.gone[r,b_][i,ro] if L.b[b_]==0 else oget(i,r,ro,pl[b_],pl[b_]+1)).float() for b_ in range(d)]+[w[r][:,p].float()],1) for ro,w in(('K',Ly.wk),('V',Ly.wv)));m=torch.tensor([L.b[b_]==0 for b_ in range(d)],device=s.dev).repeat_interleave(128);m=torch.cat([m,torch.zeros(len(p),dtype=torch.bool,device=s.dev)]);l=q[r].view(H,4,D)@k.transpose(1,2)*sc;w=torch.softmax(l.masked_fill(m,float('-inf')),-1);y=(w@v).reshape(16,D);e=rel(o[r],y);g0=float(w[...,m].sum());f=torch.softmax(l,-1)
                tally('attention against dense torch over all blocks, dropped ones at -inf',e);tally('mass on dropped tokens in it = 0',g0,g0==0);tally('(must be large) the same without the mask',rel(o[r],(f@v).reshape(16,D)));tally('(for scale) mass the dropped tokens would have',f[...,m].sum(-1).max())
                if not(e<.02 and g0==0): J.bad.append(('attention, dropped blocks',i,r,float(e),g0))
# ---------------------------------------------------------------- driver
def sdpa(prev):
    def fn(module,q,k,v,mask,scaling=None,**kw):
        """chunk169's prompt attention; for an SPs row its codec calls (K, then V) go to the signed code"""
        if J.cur is None or q.shape[2]<=1: return prev(module,q,k,v,mask,scaling=scaling,**kw)
        r,li,ro,f=J.cur,module.layer_idx,iter('KV'),(Q.qpack,Q.qunpack)
        def qp(x,w):
            role=next(ro);X=x.transpose(1,2) if role=='K' else x;n=X.shape[1]//128;assert X.shape==(H,n*128,D);y=enc(X.reshape(H,n,128,D).transpose(0,1),role,[key(r,li,role,b) for b in range(n)]).transpose(0,1).flatten(1,2);J.sg+=1;return y.transpose(1,2) if role=='K' else y,None,None
        Q.qpack,Q.qunpack=qp,lambda c,mx,mn,w:c
        try: return prev(module,q,k,v,mask,scaling=scaling,**kw)
        finally: Q.qpack,Q.qunpack=f
    return fn
def install(rows):
    R.inst0();R.ls126.step_ls=C.step_cmp;b0,P0,pa0=EI.build,EF.EngineF._pack_rows,P.ArenaLayer.put_all;J.f0=EI.attend_arena_i;assert CPUT or J.f0 is AC.attend_arena_c;N=len(rows);j=[x['meta']['j'] for x in rows];plen=[len(x['prompt_ids']) for x in rows];J.rows=rows;J.ex=ex=[bool(x['meta'].get('x')) for x in rows];jt=[a=='LzJ' for a in j];T.ex=xs=[a or b for a,b in zip(ex,jt)];assert not(any(ex) and any(jt)),'FP32 and FP16 states in one batch';assert set(j)<=set(ARMS) and all(x['sched']==[[1,['exact' if e else 'rsr']]]+[[NEVER,['rsr']]]*t for x,e,t in zip(rows,xs,jt)) and (not any(ex) or 'ledger_state' in SPEC) and LS==PB;ap0=BR.apply185;M=[x['meta']['M'] for x in rows]
    def apply(eng,sl,todo,rid2row,hook):
        for r,a in todo:
            assert a==['exact' if xs[r] else 'rsr'] and len(sl.items[r]['_gen'])==1,(r,a)
            if xs[r]: R.exact(sl.state['S'],r)
        rs=[(r,a) for r,a in todo if not xs[r]]
        if rs: ap0(eng,sl,rs,rid2row,hook)
    BR.apply185=apply
    def put_all(s,r,role,w,Tc,X):      # join: the prompt's blocks
        if j[r] not in('SPs','PMK')+HK: return pa0(s,r,role,w,Tc,X)
        assert w==3 and not J.led
        if j[r]=='PMK': return pmput(r,s.li,role,0,X,16,CHK or r==0)
        if j[r] in HK: return hput(r,s.li,role,0,X,4,CHK or r==0)
        write([s.li],r,role,0,X[None],CHK or r==0,'prompt')
    def pack(s,sl):
        ev={}
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);t,d0=s._target(n),sl.done.get(r,0)
            if t>d0:
                if L.j=='HKr': reads(s,r,L,n)
                n0,a0,x0=len(L.b),L.a,L.x;assert (t-d0)%128==0 and d0==128*n0,(r,n,t,d0,n0);q=L.add((t-d0)//128,n);ev[r]=(n0,len(L.b),a0,L.a,q,x0 and not L.x);assert L.a==a0 or a0>=n0 or L.nd==len(q)      # 3 -> 2 bit only before the first drop: place = number
                if L.a>a0<n0: lower(s,sl,r,a0,min(L.a,n0),a0,CHK or r==0)
        P0(s,sl)
        for r,(n0,n1,a0,a1,dq,cx) in ev.items():
            k=max(a0,n0);L=J.led[r];c=dq and (CHK or r==0)
            if a1>k: at=L.slot.index(k);assert L.slot[at:at+a1-k]==list(range(k,a1))
            if c:      # places before the new block goes in; the dropped block's copy
                u=len(L.slot);old={(i,ro):oget(i,r,ro,0,u).clone() for i in s.att for ro in 'KV'}
                if CHK: J.gone[r,dq[0]]={z:x[:,at*128:at*128+128].clone() for z,x in old.items()}
            if a1>k:
                p=torch.arange(k*128,a1*128,device=s.dev)%EF.W
                for role,w in(('K','wk'),('V','wv')):
                    if L.j=='PMK': [pmput(r,i,role,k,getattr(sl.cache.layers[i],w)[r][:,p],L.w0[z],CHK or r==0) for z,i in enumerate(s.att)];continue
                    if L.h: [hput(r,i,role,k,getattr(sl.cache.layers[i],w)[r][:,p],L.wn,CHK or r==0) for i in s.att];continue
                    write(s.att,r,role,k,torch.stack([getattr(sl.cache.layers[i],w)[r][:,p] for i in s.att]),CHK or r==0,'window',at)
            if c:
                m=torch.ones(128*u,dtype=torch.bool,device=s.dev);m[at*128:at*128+128]=False;ok=len(dq)==1 and a1==n1
                for (i,ro),x in old.items(): y=oget(i,r,ro,0,u);z=torch.equal(x[:,m],y[:,m]) and not (x[:,~m]==y[:,~m]).all();tally('kept blocks at a drop = before, bytes; the dropped one gone',0,z);ok&=z
                ok or J.bad.append(('kept blocks at a drop',r,n1,dq))
            if L.h: [hdown(s,r,z,w,CHK or r==0) for z,w in L.ev]
            if L.j=='PMK': [halve(s,r,z,w,n1,CHK or r==0) for z,w in L.ev]
            if a1<n1 and a1: pack3(s,sl,r,n0,n1,a0,a1,CHK)
            J.a2[r]=128*len(L.slot);J.dr[r]=128*L.nd;u=len(L.slot)
            if cx:      # = joint107.py
                for d in sl.state['S'].values(): d['f32'][r]=d['f32'][r].half().float()
                e=R.narrow(s.state_store,sl.state['S'],r);T.err[r]=e;ap0(s,sl,[(r,['rsr'])],None,None);print(f'[j107] row {r} {rows[r]["rid"]}: state converted at {int(sl.lens[r])} tokens, {L.a} of {n1} KV blocks at 2 bit, ledger {L.now()}, relative squared error median {np.median(e):.5f} max {e.max():.5f}',flush=True)
            if (L.first or L.j=='PMK' or L.h) and (CHK or n1%16==0):      # what is stored against the ledger
                J.chk+=1;ok=all(int(d['mode'][r])==(0 if ex[r] or L.x else 2) for d in sl.state['S'].values()) and all(int(sl.done[r])==128*n1 and sl.rows[r][i][0][0][:2]==(3,3) for i in s.att)
                for i in s.att:
                    for role in 'KV':
                        x=oget(i,r,role,0,u).float();ok&=bool((x.reshape(H,u,-1).abs().amax((0,2))>0).all()) and not bool(oget(i,r,role,u,J.T2//128).any())
                        if a1<n1: c,mx,_=view(sl.cache.layers[i],r,role,0,n1-a1);c=Q.unpack3_codes(c.contiguous()).reshape(H,-1,n1-a1,128) if role=='K' else Q.unpack3_codes(c.contiguous()).reshape(H,n1-a1,-1);ok&=bool(((c.amax((0,1,3)) if role=='K' else c.amax((0,2)))>3).all())
                if not ok: J.bad.append(('stored blocks',r,n1,a1))
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);b=L.now();L.mx=max(L.mx,b);J.by[r,n]=b;J.n2[r,n]=L.n2();J.pw[r,n]=L.w if L.j=='PMK' else [L.b.count(4),L.b.count(3),L.b.count(2)]+[0]*5 if L.h else 0;J.nd[r,n]=L.nd;assert len(L.slot)+L.nd==L.a;J.last[r]=n
            if b>M[r]: J.bad.append(('over M',r,n,b,M[r]))
        dn=any(e[4] for e in ev.values())
        if ev and CHK and (J.nk<40 or dn and J.nkd<60) and J.arg: J.nk+=1;J.nkd+=dn;kcheck(s,sl)
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;dev=eng.dev;A=len(eng.att);HB=lambda b:b*2048+256+(1024 if b==2 else 256);bits=[int(b) for q in range(24) for b in eng.state_store.lay[q].bits];assert sum(map(HB,bits))+8*264*768+96==(6997856 if SPEC['plan']=='I7' else PB),'plan bytes'
        assert (A,eng.nkv,eng.hd)==(8,H,D) and 2*A*H*P.part_bytes(3,128,D)==B3 and 2*A*H*EF.W*D*2==WIN and all(eng._target(n)==128*tgt(n) for n in(100,128,129,255,256,257,1000)),'KV bytes'
        end=max(p+x['n_end'] for p,x in zip(plen,rows))+1;J.by=np.zeros((N,end),np.int64);J.n2=np.zeros((N,end),np.int16);J.nd=np.zeros((N,end),np.int16);J.pw=np.zeros((N,end,8),np.uint8);J.ks=torch.zeros(N,2,2,3,device=dev,dtype=torch.float64)
        J.T2=P.up(128*max(tgt(end),1),1024);J.ov={i:tuple(torch.zeros(EF.MF,H*D*J.T2*2,dtype=torch.uint8,device=dev) for _ in 'KV') for i in eng.att};J.a2=torch.zeros(EF.MF,dtype=torch.long,device=dev);J.ms={i:torch.zeros(EF.MF,J.T2//128,device=dev) for i in eng.att} if 'HKr' in j else None;J.dr=torch.zeros_like(J.a2);J.meta2=torch.tensor([[16,16,J.T2]]*EF.MF,dtype=torch.int32,device=dev);print(f'[j107] second arena: BF16, {J.T2} tokens a row, {EF.MF*16*2*H*D*J.T2/2**30:.1f} GiB (true bytes are in the ledger)',flush=True);c=[0];any(ex) and print(f'[j107] OVER THE CAP: {sum(ex)} of {N} rows hold the EXACT state (FP32 here; {XB} B at FP16, {XF} B at FP32); ledger and KV schedule charge {LS} B for it. Room only, not an arm inside the cap',flush=True);pf,st=eng.prefill,eng.step
        if not CPUT: from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF;AF['sdpa']=sdpa(AF['sdpa'])
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'] and chunk169.CK['w']==3;J.cur=r if j[r]=='SPs' else None;J.sg=0;BR.B.FP['on']=xs[r];chunk169.CK['w']=16 if j[r]=='PMK' else 4 if j[r] in HK else 3
            try: out=pf(ids,*b,**q)
            finally: J.cur=None;BR.B.FP['on']=False;chunk169.CK['w']=3
            assert CPUT or J.sg==(16 if j[r]=='SPs' and (len(ids)-1)//128>1 else 0),('codec calls of the prompt',J.sg);e=-(-len(ids)//128);want=1 if xs[r] else e;assert len(d170.TC)==24 and set(d170.TC.values())=={want},('encodes of the prompt',d170.TC,want);d170.TC.update({q:e for q in d170.TC});return out
        def step(sl,toks,m=None):
            if not J.led:
                for r in range(N):
                    L=J.led[r]=Row(j[r],sl.done[r]//128,M[r],plen[r],rows[r]['meta'].get('pmk'));J.a2[r]=128*L.a;J.tc[r]=plen[r];L.first=plen[r] if L.a and j[r] not in('PMK',)+HK else None;assert sl.done[r]==128*tgt(plen[r]) and all(sl.rows[r][i][0][0][:2]==(3,3) for i in eng.att)
                    if L.now()>M[r]: J.bad.append(('the prompt does not fit',r))
            hf=[r for r in range(N) if J.led[r].x and sl.items[r] is not None]
            if hf:      # what the step reads is an FP16 value (= joint107.py: the whole slab in place; slabs of codec and ended rows are idle)
                for d in sl.state['S'].values():
                    x=d['f32'];y=x.half();x.copy_(y)
                    if J.nst%512==0: J.hmax=torch.maximum(torch.as_tensor(J.hmax,device=dev),y[torch.tensor(hf,device=dev)].abs().max().float())
            J.nst+=1;return st(sl,toks,m)
        eng.prefill,eng.step=prefill,step;return eng,ctx
    EI.build,EF.EngineF._pack_rows,P.ArenaLayer.put_all,EI.attend_arena_i=build,pack,put_all,attend
def finish(out):
    C.finish(out);rows=J.rows;N=len(rows);bad=J.bad;j=[x['meta']['j'] for x in rows];p=[len(x['prompt_ids']) for x in rows];g=T.eng.graph_info;L=[J.led[r] for r in range(N)];first=np.array([l.first or -1 for l in L]);la=np.array([J.last.get(r,p[r]) for r in range(N)]);M=np.array([l.M for l in L]);mx=np.array([l.mx for l in L]);w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();ks=J.ks.cpu().numpy();sx=np.array([(L[r].sx or -1) if j[r]=='LzJ' else p[r] for r in range(N)])
    if '--no-graph' not in sys.argv and not(g['failed'] is None and g['replays']>0): bad.append(('graph',g))
    for r in range(N):
        n=0 if J.ex[r] or sx[r]<0 else la[r]-sx[r]
        if not (w[r]==n).all(): bad.append(('codec writes',rows[r]['rid'],n,w[r].min(),w[r].max()))
        if mx[r]>M[r]: bad.append(('over M',rows[r]['rid'],mx[r],M[r]))
    f=lambda x:(lambda x:f'{int(np.median(x))} [{x.min()}, {x.max()}]' if len(x) else 'never')(np.array([v for v in x if v>=0]))
    for a in dict.fromkeys(j):
        i=[r for r in range(N) if j[r]==a];k=ks[i].sum(0);q=lambda z,c:f'relative squared error {k[z,c,0]/k[z,c,2]:.4f} slope {k[z,c,1]/k[z,c,2]:.4f}'
        print(f'[j107] {a}: rows {len(i)}, largest ledger {mx[i].max()} B (budget {M[i].min()} to {M[i].max()}; largest share {(mx[i]/M[i]).max():.4f}), first 2-bit block {f(first[i])}, 2-bit blocks at the end {f([L[r].n2() for r in i])} of {f([len(L[r].b) for r in i])}'+(f'; rows with dropped blocks {sum(L[r].nd>0 for r in i)}, dropped a row {f([L[r].nd for r in i])}, first drop {f([L[r].fd or -1 for r in i])}' if a=='LzD' else '')+(f'; state FP16 ({XB} B) at the start, converted in {sum(sx[r]>0 for r in i)} rows, at {f(sx[i])} cached tokens' if a=='LzJ' else '')+(f'; PM-KVQ {rows[i[0]]["meta"]["pmk"]}, codec {DSHA}, cached tokens at which a layer reaches 8, 4, 2 bit: '+', '.join(f([n for r in i for n,z,w in L[r].log if w==v]) for v in(8,4,2))+', relative squared error and slope of each halving '+str({k:(round(float(v[0]/v[2]),5),round(float(v[1]/v[2]),4)) for k,v in J.pq.items()}) if a=='PMK' else '')+(f'; codec {DSHA}, cached tokens at the first lowering to 3, 2 bit: '+', '.join(f([next((n for n,z,w in L[r].log if w==v),-1) for r in i]) for v in(3,2))+', blocks at 4 / 3 / 2 bit at the end '+' / '.join(f([L[r].b.count(v) for r in i]) for v in(4,3,2))+', relative squared error and slope of each lowering '+str({k[1:]:(round(float(v[0]/v[2]),5),round(float(v[1]/v[2]),4)) for k,v in J.pq.items() if k[0]==a}) if a in HK else '')+(lambda x:f'; {len(x)} rows with the exact state: OVER THE CAP, ledger - {LS} + {XB} (FP16) = up to {mx[x].max()-LS+XB} B' if x else '')([r for r in i if J.ex[r]])+(f'; 3 -> signed 2 bit ({CVT}) K {q(0,0)}, V {q(1,0)}'+(f'; the same blocks without slope one (checked rows) K {q(0,1)}, V {q(1,1)}' if k[0,1,2]>0 else '') if k[0,0,2]>0 else ''),flush=True)
    for n,(c,e,o) in sorted(J.ck.items()): print(f'[j107] check {n}: {c} times, largest relative error {e:.2e}'+(f', bit for bit {o}' if '=' in n else ''),flush=True)
    c=lambda n:max([v[1] for k,v in J.ck.items() if n in k] or [0])
    if CHK and any(l.nd for l in L) and not(J.nkd and c('without the mask')>10*c('dropped ones at -inf')): bad.append(('the reference does not see the dropped blocks',J.nkd,c('without the mask')))
    if not np.isfinite(float(J.hmax)): bad.append('FP16 overflow')
    if 'LzJ' in j: print(f'[j107] largest |state| held in FP16 {float(J.hmax):.1f}',flush=True)
    if 'HKr' in j: np.savez_compressed(out+'.reads.npz',rn=np.array([(r,n,m.shape[1]) for r,n,m in J.tr]),mass=np.concatenate([m.ravel() for _,_,m in J.tr]),low=np.array([(r,*x) for r in range(N) for x in L[r].log if j[r] in HK]))
    np.savez_compressed(out+'.j107.npz',nd=J.nd,fdrop=[l.fd or -1 for l in L],exact=J.ex,real=[int(m)-LS+XB if e else int(m) for m,e in zip(mx,J.ex)],j=j,rids=[x['rid'] for x in rows],plen=p,M=M,maxb=mx,first=first,state=sx,pw=J.pw if {'PMK',*HK}&set(j) else np.zeros(0),xb=XB,last=la,ledger=J.by,n2=J.n2,ks=ks,ksha=KSHA,cvt=CVT);print(f'[j107] signed 2-bit code {KSHA}; stored blocks read back {J.chk} times; '+('ALL CHECKS PASS' if not bad else f'FAIL (output written), {len(bad)}: {bad[:6]}'),flush=True);assert not bad
def main():
    out=sys.argv[sys.argv.index('--out')+1];S,rows=SPEC,SPEC['rows'];assert S['mode']=='gen' and C.NAME==S['cmp'] and (S['plan'],S['cmp']) in(('HX1017','HX1017_u2'),('HX1017','P103_HX1017'),('G8','P110_G8'),('I7','P110_I7')) and BN.EI.MF==len(rows) and S['plan'] in('G8','I7','U4S','U6','HX1017') and CVT in('slope','plain'),(C.NAME,BN.EI.MF)
    if '--stat-from' not in sys.argv: sys.argv+=['--stat-from','16']
    BN.install=lambda:install(rows)
    if all(x['meta'].get('x') for x in rows): BN.install();BR.main()      # br190.main sums up its rsr rows: there are none
    elif any(x['meta']['j']=='LzJ' for x in rows):      # = br190.main, which fails when no row was ever under the codec
        BN.install();BR.main();Z=BN.S
        for r in list(Z.active): BN.retire(r,Z.active[r])
        k=sorted(Z.done);k and np.savez(out+'.rsr.npz',rids=np.array([rows[r]['rid'] for r in k]),kind=np.array([Z.kind[r] for r in k]),writes=np.array([Z.writes[r] for r in k]),st=np.stack([Z.done[r] for r in k]),lam=BN.LAM,table=BN.TAB)
    else: BN.main()
    finish(out)
# ---------------------------------------------------------------- CPU test
def st_split(qf,ak,av,meta,done,MO,LO,OO,sc,nst,nsp):
    """torch twin of the split kernel; what the kernel leaves unwritten is NaN here"""
    N=qf.shape[0];q=qf.view(N,H,4,D);S=512*AC.NWARP;[x.fill_(float('nan')) for x in(MO,LO,OO)]
    for r in range(N):
        n=int(done[r]);w,_,Tc=map(int,meta[r])
        if n<=0: continue
        if w==16: k,v=ak[r].view(BF)[:H*D*Tc].view(H,D,Tc).transpose(1,2)[:,:n].float(),av[r].view(BF)[:H*D*Tc].view(H,Tc,D)[:,:n].float()
        else: L=types.SimpleNamespace(ak=ak,av=av,nkv=H,D=D,Tcap=Tc);L.view=types.MethodType(P.ArenaLayer.view,L);k,v=(get3(L,r,o,0,n//128).float() for o in 'KV')
        for sp in range(-(-n//S)):
            c=slice(sp*S,min(n,sp*S+S));e=q[r]@k[:,c].transpose(1,2)*sc;m=e.amax(-1);p=(e-m[...,None]).exp()
            for x,y in((MO,m),(LO,p.sum(-1)),(OO,p@v[:,c])): x.view(N,H,nst,16,*x.shape[1:])[r,:,sp,:4]=y
def st_ring(qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp):
    N=qf.shape[0];q=qf.view(N,H,4,D);W=EF.W//nrp
    for r in range(N):
        for x in range(nrp):
            a0=int(done[r])+x*W;a1=min(int(lens[r])+1,a0+W);z=[y.view(N,H,nst,16,*y.shape[1:])[r,:,nsp+x] for y in(MO,LO,OO)];z[0].fill_(float('-inf'));z[1].zero_();z[2].zero_()
            if a0<a1: p=torch.arange(a0,a1)%EF.W;e=q[r]@Ly.wk[r][:,p].float().transpose(1,2)*sc;m=e.amax(-1);u=(e-m[...,None]).exp();z[0][:,:4],z[1][:,:4],z[2][:,:4]=m,u.sum(-1),u@Ly.wv[r][:,p].float()
def st_merge(MO,LO,OO,done,out,nsp,nst,nrp,SPL):
    N=out.shape[0];m,l,o=(x.view(N,H,nst,16,*x.shape[1:])[:,:,:,:4] for x in(MO,LO,OO))
    for r in range(N): i=[*range(nsp,nst),*range(max(0,-(-int(done[r])//SPL)))];a=(m[r][:,i]-m[r][:,i].amax(1,keepdim=True)).exp();out[r]=((a[...,None]*o[r][:,i]).sum(1)/(a*l[r][:,i]).sum(1)[...,None]).reshape(16,D)
def st_f0(qr,Ly,meta,done,lens,sc,nsp_in):
    """attn126c.attend_arena_c on the twins"""
    SPL=512*AC.NWARP;nsp=(nsp_in*EF.SPLIT+SPL-1)//SPL;nrp=EF.W//EJ.RING_PART;nst=nsp+nrp;N=qr.shape[0];MO,LO=(torch.empty(N*H*nst*16) for _ in'ab');OO=torch.empty(N*H*nst*16,D);st_split(qr,Ly.ak,Ly.av,meta,done,MO,LO,OO,sc,nst,nsp);st_ring(qr,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp);out=torch.empty(N,16,D);st_merge(MO,LO,OO,done,out,nsp,nst,nrp,SPL);return out
def data(g,n,h=H): return ((torch.randn(h,n,D,generator=g)*torch.randn(h,1,D,generator=g).mul(.7).exp()*torch.randn(h,n,1,generator=g).mul(.3).exp()+1.5*torch.randn(h,1,D,generator=g))).to(BF)      # channels of unequal size and mean
def cpu():
    torch.set_grad_enabled(False);g=torch.Generator().manual_seed(0);import mk138b as MK;ran=sw=0
    X=data(g,1280)
    def plain(x,role,w):      # min / max codes written out
        t=(x.transpose(1,2) if role=='K' else x).float();t=t.reshape(*t.shape[:2],-1,128);lo,hi=t.amin(-1,keepdim=True),t.amax(-1,keepdim=True);c=((t-lo)/((hi-lo)/(2**w-1)).clamp_min(1e-10)).round().clamp(0,2**w-1);lo,hi=lo.to(BF).float(),hi.to(BF).float();y=(c*((hi-lo)/(2**w-1)).clamp_min(1e-10)+lo).to(BF).flatten(-2);return y.transpose(1,2) if role=='K' else y
    for role in 'KV':
        x=X;o=[]
        for w in(8,4,2):
            y=pm0(x,role,w,True);assert torch.equal(FQ(x,role,w),plain(x,role,w)) and torch.equal(y[:,0],X[:,0]) and torch.equal(y[:,128:],FQ(x[:,128:],role,w));d=pm0(X,role,w,True);e=lambda a:float((a.float()-X.float()).square().sum()/X.float().square().sum());o.append(f'{w} bit: error {e(y):.5f}, straight from the exact values {e(d):.5f}, values that differ {float((y!=d).float().mean()):.4f}');x=y
        print(f'[cpu] PM-KVQ codec {role} = drv3.fq = the plain formula, bit for bit; halving chain on toy data:','; '.join(o),flush=True)
    for m in(MK.M,60245344,52000000):
        for p in(28,128,129,217,568,1543):
            for xb in {XB,25165824}:
                if xb!=XB: continue
                end=p+16384 if m==MK.M else p+1500;L=Row('LzJ',tgt(p),m,p);F=MK.simJ(p,end,m,xb)
                if None in F.values() or L.now()>m: continue
                ran+=1
                for n in range(p+1,end+1):
                    if tgt(n)-len(L.b): L.add(tgt(n)-len(L.b),n)
                    assert (L.x,L.n2(),L.now())==F[n] and L.now()<=m,(p,n,L.x,L.n2(),L.now(),F[n])
                sw+=not L.x
    for fin in([2]*8,[2]*7+[4],[4]*8):
        for nb in(139,64,16):
            for p in(28,217,568,1543):
                end=min(p+16384,128*nb+255)
                if tgt(p)*PQB[16]>nb*PQB[2]: continue
                L=Row('PMK',tgt(p),1<<40,p,dict(fin=fin,nb=nb));F=MK.simP(p,end,fin,nb);assert None not in F.values();ran+=1
                for n in range(p+1,end+1):
                    if tgt(n)-len(L.b): L.add(tgt(n)-len(L.b),n)
                    assert (L.w,L.now())==F[n],(p,n,L.w,L.now(),F[n])
    print('[cpu] ledger, widths and state of LzJ and PMK = the closed formulas of mk138b.py at every token,',ran,'cases, states converted',sw);assert ran>20 and (sw>3 or CPS!='s138J' or XB!=25165824)
def glue():
    """install, prompts, packing, policy, all switches, both arenas, attention, checks and finish on the smoke spec (stubs as in joint107.glue and joint123.glue: model, prefill, layer steps, br185's loop, the three attention kernels as torch twins); real: Row, arenas, window, the state's conversion"""
    import tempfile,gdn126 as G,trishim190 as TR,fitref168;f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163
    torch.set_grad_enabled(False);cp=torch.device('cpu');global CHK;CHK=True;rows=SPEC['rows'];N=len(rows);tmp=tempfile.mkdtemp();pl=torch.load(os.environ['E168_PLAN'],map_location='cpu',weights_only=False)['plan'];pl={q:(torch.as_tensor(np.asarray(pl[q][0])),torch.as_tensor(np.asarray(pl[q][1])).float()) for q in pl};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);u8=torch.uint8
    lay={q:G.Lay(*pl[q],cp) for q in range(24)};st={q:dict(codes=z(N,L.NB,t=u8),aux=z(N,L.NA,t=torch.float16),qp=z(N,8,32,128,t=u8),qps=z(N,8,32),qv=z(N,8,32,128,t=u8),qvs=z(N,8,32),f32=z(N,32,128,128),mode=torch.ones(N,dtype=torch.int32)) for q,L in lay.items()};ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32))
    d170.TT=d170.SB=z(N,t=torch.int32);C.CS.clear();T.o1.clear();torch.cuda.synchronize=lambda *a:None;g=torch.Generator().manual_seed(0);end=max(len(x['prompt_ids'])+x['n_end'] for x in rows)+1;Tc=P.up(end,1024);att=list(range(3,32,4))
    e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);lys={i:P.ArenaLayer(e0,i,Tc) for i in att};sl=types.SimpleNamespace(state={'S':st},items=[None]*N,lens=torch.zeros(N,dtype=torch.long),done={},rows=[None]*N,cache=types.SimpleNamespace(layers=lys),meta_h=torch.tensor([3,3,Tc],dtype=torch.int32).expand(8,N,3),set_meta=lambda r:None);KN.update(split=st_split,ring=st_ring,merge=st_merge);EI.attend_arena_i=st_f0
    base=data(g,1999);col=lambda r,n:base[:,(n*7+13*r)%1999];seen=[];SL=dict(ok=True,n=0)
    class Eng:
        _target=staticmethod(lambda n:128*tgt(n))
        def step(s,sl_,toks,m=None):
            for q in range(24): C.CS[q][1][torch.tensor([x is not None for x in sl_.items])&(st[q]['mode']==2),:,0]+=1
            for r in range(N):
                if sl_.items[r] and int(st[7]['mode'][r])==0: x=st[7]['f32'][r];SL['n']+=1;SL['ok']&=torch.equal(x.half().float(),x)      # what the step reads is an FP16 value
            st[7]['f32'].mul_(1.0001);d170.TT.add_(1)
            for r in range(N):
                n=int(sl_.lens[r])
                if sl_.items[r]:
                    for k,i in enumerate(att): lys[i].wk[r][:,n%256]=col(r,n+k);lys[i].wv[r][:,n%256]=col(r+5,n+k)
            for r in range(N): sl_.lens[r]+=sl_.items[r] is not None
            EF.EngineF._pack_rows(s,sl_);return torch.zeros(N,50)
    def pf(ids): seen.append((BR.B.FP['on'],chunk169.CK['w']));d170.TC.clear();d170.TC.update({q:1 if BR.B.FP['on'] else -(-len(ids)//128) for q in range(24)})
    for q in range(24): C.CS[q]=(None,torch.zeros(N,32,5))
    eng=Eng();vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1));EF.EngineF._pack_rows=lambda s,sl_:P.EngineArena._pack_rows(s,sl_);BN.EI.build=lambda *a,**k:(eng,None);BR.apply185=lambda e,s_,td,a,b:[d['mode'].__setitem__(r,2) for r,_ in td for d in st.values()]
    def loop():
        e,_=EI.build();J.arg.update({i:(1/16,(Tc+1023)//1024) for i in att})
        for r,x in enumerate(rows):
            L=len(x['prompt_ids']);e.prefill(list(x['prompt_ids']));t=e._target(L);sl.rows[r]={i:[[(3,3,Tc)],[],0] for i in att};sl.lens[r]=L;sl.done[r]=t;sl.items[r]=dict(x=x,_gen=[0]);d170.TT[r]=d170.TC[0]
            for q in range(24): st[q]['f32'][r]=torch.randn(32,128,128,generator=torch.Generator().manual_seed(q))
            for k,i in enumerate(att):
                f=lambda o,a,b:torch.stack([col(r+o,n+k) for n in range(a,b)],1)
                if t: lys[i].put_all(r,'K',3,Tc,f(0,0,t));lys[i].put_all(r,'V',3,Tc,f(5,0,t))
                p=torch.arange(t,L)%256;lys[i].wk[r][:,p]=f(0,t,L);lys[i].wv[r][:,p]=f(5,t,L)
        BR.apply185(e,sl,[(r,x['sched'][0][1]) for r,x in enumerate(rows)],None,None)
        while any(sl.items):
            e.step(sl,None,N)
            for r,it in enumerate(sl.items):
                if it: it['_gen'].append(0);sl.items[r]=it if len(it['_gen'])<it['x']['n_end'] else None
            for r in range(N):
                if sl.items[r] is None: sl.lens[r]=0;sl.done.pop(r,None)
    out=tmp+'/o';BR.main=loop;C.finish=lambda o:None;BN.main=lambda:(BN.install(),loop());sys.argv+=['--out',out];main();q=np.load(out+'.j107.npz');import mk138b as MK
    print('[cpu] glue:',MK.check(q,rows,XB));assert seen==[(x['meta']['j']=='LzJ',{'PMK':16,'HKs':4,'HKr':4}.get(x['meta']['j'],3)) for x in rows] and SL['ok'],(seen,SL);assert J.nk and any('with 2-bit' in k for k in J.ck);c=lambda k:any(k in n for n in J.ck)
    if CPS=='s138J': assert SL['n']>1000 and len(T.err)>=3 and c('3 -> 2');print('[cpu] FP16 states read as FP16 values',SL['n'],'times; conversions',len(T.err))
    else: assert all(c(f'halved to {w} bit') for w in(8,4,2)) and c('before a halving')
    print('[cpu] ALL PASS')
if __name__=='__main__': (cpu(),glue()) if CPUT else main()
