"""joint166u.py (step 166, arms cU8, cU6, cU4) = joint138.py (text read at run time, not edited, hash pinned) with the static cell of 2611.38968: uniform state width + uniform KV width, spec 'uni' = {b, kv, ef}
  code     asymmetric uniform, group 128, scale (max - min) / (2^b - 1), zero point round(-min / scale) (their Eq. 7). Groups: KV along the head dimension of each token (256 = 2 groups); state along d_v (one a row of each head's 128 x 128). KV is rounded in the model's own basis: the engine keeps K and V Hadamard-rotated, so they are rotated back, rounded, rotated again (BF16)
  state    the engine's exact FP32 slab (mode 0, no plan, no write queue), rounded once a token: before a step reads it, all that the last token wrote is in it. Prompt in full precision, its last state rounded once (their text). ef = 1: residual added before the rounding (Eq. 11), 0 after the prompt, 16 bit a value charged
  KV       "quantized at the moment it is written to the cache": every token at kv bit from its own step on, so no exact window is held or charged; the prompt's attention reads rounded K and V of all its tokens
  ledger   |S| b / 8 + 98,304 x 4 [+ 2 |S|] + 4 heads x 8 layers x 2 x (256 kv / 8 + 8) a cached token
Assumed, the paper does not say: (1) 16 bit for a scale and 16 for a zero point (its own footprint b_k |KV| + b_s |S| leaves both out; without them the state is 393,216 B smaller, KV at 2 bit 4,096 B a token); (2) the prompt's KV is rounded while it is read, not after; (3) the convolution state stays exact and is not charged, as in every arm here
Differs from the paper: state arithmetic FP32 (theirs BF16; in its favour); weights W4 as in all our arms (theirs BF16)
usage, env as joint138.py (plan HX1017 is only the engine's layout: no row uses it)"""
import os,sys,hashlib
DH_=os.path.dirname(os.path.abspath(__file__));H138='5d2a1766d66a0723033051f2f220f150'
EXTRA='''
UN=SPEC['uni'];NS=24*32*128*128;US=NS*UN['b']//8+24*32*128*4+(2*NS if UN['ef'] else 0);UK=8*H*2*(D*UN['kv']//8+D//128*4)
class U: seen=set();res={};n=0;look=0
def rtn(x,b):
    """groups of 128 along the last axis"""
    s0=x.shape;t=x.float().reshape(*s0[:-1],-1,128);lo,hi=t.amin(-1,keepdim=True),t.amax(-1,keepdim=True);s=((hi-lo)/(2**b-1)).clamp_min(1e-12);z=(-lo/s).round();return (((t/s).round()+z).clamp(0,2**b-1).sub_(z).mul_(s)).reshape(s0)
def kvr(x):
    """K or V of the store (rotated basis), last axis = head dimension"""
    h=EF.HP.hadamard(D,x.device).float();return (rtn(x.float()@h.t(),UN['kv'])@h).to(BF)
def enc(X,role,keys,f=None): return kvr(X)
direct=enc
def off(x):
    """largest distance of stored K / V from their own code, in steps (an exact value: up to .5)"""
    y=x.float()@EF.HP.hadamard(D,x.device).float().t();t=y.reshape(-1,128);s=((t.amax(-1)-t.amin(-1))/(2**UN['kv']-1)).clamp_min(1e-12);return float(((y-rtn(y,UN['kv'])).reshape(-1,128).abs().amax(-1)/s).max())
att0=attend
def attend(qr,Ly,meta,done,lens,sc,nsp_in):
    """the new token's K and V (position lens) are rounded before the first read"""
    a=torch.arange(qr.shape[0],device=qr.device);p=lens[:len(a)].long()%EF.W
    for w in(Ly.wk,Ly.wv): w[a,:,p]=kvr(w[a,:,p])
    return att0(qr,Ly,meta,done,lens,sc,nsp_in)
def levels(x): t=x.float().reshape(-1,128).sort(-1)[0];return int((t[:,1:]!=t[:,:-1]).sum(-1).max())+1
def uni_round(sl,eng):
    """before a step: what the last step (or the prompt) left is stored at its width"""
    live=[r for r in range(len(J.rows)) if sl.items[r] is not None];new=[r for r in live if J.rows[r]['rid'] not in U.seen];dev=eng.dev;N=len(J.rows);ck=CHK or U.n%512==0
    for j,d in sl.state['S'].items():
        if CPUT and j not in(0,23): continue      # the stub engine's CPU test: two layers are enough and 12 times faster
        x=d['f32']
        if UN['ef']:
            e=U.res.setdefault(j,torch.zeros_like(x))
            for r in new: e[r]=0
            x.add_(e);y=rtn(x,UN['b']);torch.sub(x,y,out=e);x.copy_(y)
        else: x.copy_(rtn(x,UN['b']))
        if ck and j in(0,23): U.look+=1;l=levels(x[live[0]]);l<=2**UN['b'] or J.bad.append(('state levels',j,l))
    a=torch.arange(N,device=dev);p=torch.tensor([(int(sl.lens[r])-1)%EF.W if sl.items[r] is not None else 0 for r in range(N)],device=dev)
    for i in eng.att:
        for w in(sl.cache.layers[i].wk,sl.cache.layers[i].wv):
            for r in new: w[r]=kvr(w[r])
            for r in(live if CPUT else ()): w[r,:,p[r]]=kvr(w[r,:,p[r]])      # the stub engine does not call attend; row by row: a CPU product of another batch size differs in the last bit
            if ck and i==eng.att[0]: r=live[0];n=int(sl.lens[r]);l=off(w[r][:,torch.arange(max(0,n-EF.W),n,device=dev)%EF.W]);l<=.1 or J.bad.append(('KV in the window is not at its width',r,n,l))
    U.seen|={J.rows[r]['rid'] for r in new};U.n+=1
'''
def text():
    F=os.path.join(DH_,'joint138.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h==H138,('joint138.py has changed',h)
    for a,b in(("    s.j,s.M,s.np=j,M,-(-p//128);","    s.j,s.M,s.np,s.n=j,M,-(-p//128),p;"),("    def now(s): return ","    def now(s): return US+UK*s.n if UN else "),("n=int(sl.lens[r]);b=L.now();","n=L.n=int(sl.lens[r]);b=L.now();"),
        ("Y=enc(U,role,ks)","Y=(enc(U,role,ks) if what=='prompt' else U)"),("W=direct(U,role,ks)","W=(direct(U,role,ks) if what=='prompt' else U)"),
        ("        r,li,ro,f=J.cur,","        J.sg+=2;return prev(module,q,rtn(k,UN['kv']).to(k.dtype),rtn(v,UN['kv']).to(v.dtype),mask,scaling=scaling,**kw)\n        r,li,ro,f=J.cur,"),("(16 if j[r]=='SPs' and (len(ids)-1)//128>1 else 0)","16"),("chunk169.CK['w']=16 if j[r]=='PMK' else 3","chunk169.CK['w']=16"),
        ("o=attend(q,Ly,","o=att0(q,Ly,"),      # a check only reads: attend would round the last token once more
        ("J.nst+=1;return st(sl,toks,m)","J.nst+=1;uni_round(sl,eng);return st(sl,toks,m)"),("# ---------------------------------------------------------------- driver\n",EXTRA+"# ---------------------------------------------------------------- driver\n"),
        ("stored = kvarn.signed of the exact block","stored = the uniform code of the block"),("print(f'[j107] signed 2-bit code {KSHA};","print(f'[j166u] {UN}: state {US} B, KV {UK} B a token, levels counted {U.look} times',flush=True);print(f'[j107] uniform code;"),
        ("any(ex) and print(f'[j107] OVER THE CAP","0 and print(f'[j107] OVER THE CAP"),("([r for r in i if J.ex[r]])","([])"),("real=[int(m)-LS+XB if e else int(m) for m,e in zip(mx,J.ex)]","real=mx"),
        ("BN.EI.MF==len(rows) and ","BN.EI.MF==len(rows) and set(UN)=={'b','kv','ef'} and all(x['meta']['j']=='SPs' and x['meta'].get('x')==1 for x in rows) and ")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint166u(joint138.py)','exec'),globals())
