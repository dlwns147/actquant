"""nest439b.py (step 439, repair of nest439.py: that one changed win179, but the accuracy driver stores KV in pages by pkv179k.py, so nothing was changed; runs r5466 to r5469 are plain-code runs): KV rows written AFTER a head has gone down to w = 3 or 2 bit get the code that older rows of that head got when they were narrowed: 4 bit min / max, then pkv179k.mid and the next width's min / max, down to w. Same pages and bytes. Changed in memory only, in pkv179k (Store.token = V, new = K). Prompt (4 bit), exact window, narrowing, state: untouched. DIAGNOSTIC, not the user's KIVI code
CHECK: the first 60 low-bit writes of each role and every 200th: the values read back equal ref179's own mm / shift chain bit for bit, else the run dies"""
import inspect,textwrap,atexit
N={('V',3):0,('V',2):0,('K',3):0,('K',2):0};C={'K':0,'V':0,'ok':0}
def apply(W):
    import torch,pkv179k as PK,ref179 as R
    def prep(x,role,w):
        """values to be coded at w; last axis = the groups of 128"""
        if w>3 or not len(x): return x
        N[role,w]+=len(x);z=x.transpose(1,2).contiguous() if role=='K' else x.contiguous();Q=PK.Q();v=z
        for u in range(4,w-1,-1):
            if u<4: v=PK.mid(v,'V',u)
            if u>w: v=Q.qunpack(*Q.qpack(v.contiguous(),u),u)
        C[role]+=1
        if C[role]<=60 or C[role]%200==0:
            r=R.mm(z,4)
            for u in range(3,w-1,-1): r=R.shift(r,u)
            assert torch.equal(Q.qunpack(*Q.qpack(v.contiguous(),w),w),r),('nest439b: not the narrowed code',role,w);C['ok']+=1
        return v.transpose(1,2).contiguous() if role=='K' else v
    PK.prep439=prep
    s=textwrap.dedent(inspect.getsource(PK.Store.token));a='Q().qpack(X[i].contiguous(),int(w))';assert s.count(a)==1;d={};exec(compile(s.replace(a,"Q().qpack(prep439(X[i].contiguous(),'V',int(w)).contiguous(),int(w))"),PK.__file__+':439','exec'),PK.__dict__,d);PK.Store.token=d['token']
    s=inspect.getsource(PK.new);a="c=enc(x[t],'K',w0)";assert s.count(a)==1;exec(compile(s.replace(a,"c=enc(prep439(x[t],'K',w0),'K',w0)"),PK.__file__+':439','exec'),PK.__dict__)
    atexit.register(lambda:print(f'[nest439] end: items written with the nested code: V tokens at 3 bit {N["V",3]}, at 2 bit {N["V",2]}; K blocks at 3 bit {N["K",3]}, at 2 bit {N["K",2]}; equal to the reference {C["ok"]} times',flush=True));print('[nest439] on',flush=True)
