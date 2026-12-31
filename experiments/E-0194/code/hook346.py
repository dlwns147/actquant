"""hook346.py (step 346): puts pcache346.py (prompts kept as files), cut346.py (cuts of a step together), a clock and a record of stored bytes into a driver of the refill family, in memory. refill346.py calls adapted(); no file is edited.
adapted(f)  f = pkv179k.adapt, the last change a driver's text gets: one line at the end of its build(), and SUBS if it is joint300 (the only driver with FILL). joint184, joint214, joint179p get the prompt files and the clock only
E346_OLD=1    neither files nor cuts: the old program, with the clock and the record beside it (for test346.py)
E346_TIME=1   the card is waited for at the start and end of every timed part, so the seconds belong to the part (a few % slower). Without it: seconds of the host only
              [t346] {json}: prompt (pass or load, + join) | state (cuts) | kv (lowering and new blocks) | checks (stored against ledger) | leave (the V token that leaves, every step) | step (all else of a step) | rest (sampling, books); each second in one part only
E346_CRC=1    OUT.c346.json: at every step that ends a block, at the first and every 64th: a 64-bit sum a slot over codes, scales, queues, modes, places, ring, counts, phases, KV pages (by place, not by page number), windows, conv state, lengths"""
import os,json,time,contextlib,numpy as np,torch
OLD=os.environ.get('E346_OLD')=='1';SYNC=os.environ.get('E346_TIME')=='1'
class K: st=['rest'];t={};n={};m=None;t0=None;steps=0;t1=None;rec=[]
def now():
    if SYNC and torch.cuda.is_available(): torch.cuda.synchronize()
    return time.perf_counter()
def mark():
    x=now()
    if K.m is not None: a=K.st[-1];K.t[a]=K.t.get(a,0.)+x-K.m
    K.m=x;return x
@contextlib.contextmanager
def sec(name):
    if K.st[-1]==name: yield;return
    mark();K.st.append(name);K.n[name]=K.n.get(name,0)+1
    try: yield
    finally: mark();K.st.pop()
def timed(name,f):
    def go(*a,**k):
        with sec(name): return f(*a,**k)
    return go
# the places of joint300's final text where cut346.py comes in; cut346 itself is imported when the engine is built, since the driver loads the engine's modules in a fixed order
SUBS=(("for r,(n0,n1,a0,a1,dq,cx) in ev.items():","for r,(n0,n1,a0,a1,dq,cx) in __import__('cut346').events(globals(),s,sl,ev,CHK).items():"),
    ("            for r in new:\n                L=J.led[r]\n","            for r in __import__('cut346').starts(globals(),s,sl,new,plen,CHK,conv):\n                L=J.led[r]\n"),
    ("    S=sl.state['S'];q=[];z=23\n","    S=sl.state['S'];q=[];z=23;Q6=__import__('cut346');LOW=Q6.low(S158.X)\n"),
    ("        low=S158.X.arr[:,r].argmax(0)      # store of every head: the latest arrival\n        if XL.on[r]:\n            for k in range(len(XL.want)): XL.want[k,r]+=low==k\n","        low=LOW[r]\n"),
    ("        if r in V2.U.pend: V2.U.pend[r]=xl_both(S,r,z,XL.m[r])","        if r in V2.U.pend and not Q6.fresh(r): V2.U.pend[r]=xl_both(S,r,z,XL.m[r])"),
    ("    out=st(sl,toks,m)\n    for r,n,k,M0 in q:\n","    Q6.want(XL,sl.items);out=st(sl,toks,m)\n    for r,n,k,M0 in q:\n"))
END='eng.prefill,eng.step=prefill,step;return eng,ctx'
def adapted(f):
    def adapt(t):
        t=f(t);R=[(END,"eng.prefill,eng.step=prefill,step;__import__('hook346').on(globals(),eng);return eng,ctx")]
        if 'fill300.on(S158' in t and not OLD: R+=SUBS
        for a,b in R: assert t.count(a)==1,('hook346: the driver has changed',t.count(a),a[:90]);t=t.replace(a,b)
        print(f"[c346] {'OLD program, clock and record only' if OLD else 'prompt files'+(', cuts together' if len(R)>1 else '; cuts as before (not the FILL driver)')}; times {'of the parts, card waited for' if SYNC else 'of the host'}",flush=True);return t
    return adapt
def on(g,eng):
    PK,S=g['PK'],g.get('S158');J=g['J'];K.st=['rest'];K.t={};K.n={};K.m=None;K.steps=0;K.rec=[];K.t1=None
    if not OLD:
        import pcache346;pcache346.wrap(g,eng)
        if S is not None and hasattr(S.X,'any_fill'): import cut346;cut346.reset()
    eng.prefill=timed('prompt',eng.prefill);C=eng.slice_cls;st=eng.step
    if not getattr(C,'t346',0): C.join=timed('prompt',C.join);C.t346=1
    def step(*a,**k):
        if K.t1 is None: K.t1=mark()
        K.steps+=1
        with sec('step'): return st(*a,**k)
    eng.step=step;PK.leave=timed('leave',PK.leave);PK.new=timed('kv',PK.new);PK.lowers=timed('kv',PK.lowers)
    if S is not None: S.convert=timed('state',S.convert);S.ok=timed('checks',S.ok)
    if 'xl_both' in g: g['xl_both']=timed('state',g['xl_both'])
    J.ov.get=timed('checks',J.ov.get);mark();K.t0=K.m
    if os.environ.get('E346_CRC')=='1':
        E=g['EF'].EngineF;p0=E._pack_rows
        def pack(s,sl):
            o=p0(s,sl);n=[int(sl.lens[r]) for r,i in enumerate(sl.items) if i is not None]
            if K.steps<=1 or K.steps%64==0 or any(v%128==0 for v in n):
                with sec('record'): K.rec.append((K.steps,record(g,s,sl)))
            return o
        E._pack_rows=pack
    f0=g['finish']
    def finish(out):
        mark();report(out,g);f0(out)
    g['finish']=finish
def report(out,g):
    t={k:round(v,2) for k,v in sorted(K.t.items())};b=K.m-(K.t1 or K.m)-K.t.get('record',0.);a=sum(v for k,v in K.t.items() if k!='record');cut=sum(K.t.get(k,0.) for k in('state','kv','checks'))
    print('[t346] '+json.dumps(dict(old=OLD,sync=SYNC,prompt_s=t.get('prompt',0.),state_cuts_s=t.get('state',0.),kv_cuts_s=t.get('kv',0.),checks_s=t.get('checks',0.),leave_s=t.get('leave',0.),steps_s=t.get('step',0.),rest_s=t.get('rest',0.),record_s=t.get('record',0.),steps=K.steps,after_first_prompts_s=round(b,2),steps_per_s=round(K.steps/max(b,1e-9),2),cuts_s=round(cut,2),all_s=round(a,2),calls=K.n)),flush=True)
    if not OLD:
        import sys
        for m in('pcache346','cut346'): m in sys.modules and sys.modules[m].report()
    if K.rec: json.dump([(n,{k:v for k,v in q.items()}) for n,q in K.rec],open(out+'.c346.json','w'))
# ---------------------------------------------------------------- record
M=-7046029254386353131
def rowsum(x):
    """[rows]: sum of the bits of each row, every place with its own odd weight, mod 2^64"""
    n=x.shape[0];v=x.reshape(n,-1);v=v.contiguous().view({1:torch.uint8,2:torch.int16,4:torch.int32,8:torch.int64}[v.element_size()]);o=torch.zeros(n,dtype=torch.int64,device=x.device)
    for a in range(0,v.shape[1],1<<20): u=v[:,a:a+(1<<20)];w=(torch.arange(a,a+u.shape[1],device=x.device)*2+1)*M;o+=((u.long()+1)*(w^(w>>29))).sum(1)
    return o
@torch.no_grad()
def record(g,s,sl):
    live=[r for r,i in enumerate(sl.items) if i is not None];S=g.get('S158');J=g['J'];st=J.ov;o={};nk=0
    def put(k,xs): q=torch.zeros(len(sl.items),dtype=torch.int64,device=s.dev);[q.mul_(1000003).add_(rowsum(x)) for x in xs];o[k]=q
    P=S.stores(sl.state['S']) if S is not None else [(None,sl.state['S'])]
    for k,(_,d) in enumerate(P): Q=sorted(d);[put(f'store{k}.{n}',[d[q][n] for q in Q]) for n in('codes','aux','qp','qps','qv','qvs','mode')]
    if S is not None:
        X=S.X;put('at',X.at);put('TT',[S.d170.TT])
        if getattr(X,'any_fill',False): n=len(sl.items);[put('ring.'+k,[f[k].view(n,-1) for f in X.F]) for k in('fk','fv','fvs','fg','fb','fn','ph','fc')];put('gates',[*X.ae,*X.af])
        put('cs',[m.cs[q] for m in X.M for q in sorted(m.cs)])
    L=sl.cache.layers;put('window',[y for i in s.att for y in(L[i].wk,L[i].wv)]);put('conv',[x for i in s.rec for x in L[i].conv_states.values() if torch.is_tensor(x)]);put('len',[J.a2])
    o={k:v.cpu().tolist() for k,v in o.items()};o={k:{r:v[r] for r in live} for k,v in o.items()};o['n']={r:int(sl.lens[r]) for r in live};kv=o['kv']={}
    for r in live:
        q=[]
        for z in(0,1):
            n,w=st.n[:,r,:,z],st.w[:,r,:,z];b=np.arange(st.NB)[None,None,:,None];f=b<(n-z)[...,None,None];c=f&(np.arange(4)<w[...,None,None]);p=st.h[:,r,:,:,6*z:6*z+4][c];e=st.h[:,r,:,:,6*z+4][f[...,0]]      # not V's newest block: its page fills token by token and holds old bytes until then; its tokens are in the window's sum
            for a,T in((p,st.C),(e,st.S)): q.append(int(rowsum(T[st.t(a)][None])[0]) if len(a) else 0)
            assert (st.tab[:,r].cpu().numpy()==st.h[:,r]).all(),'page table'
            q.append(n.tolist()+w.tolist())
        kv[r]=q
    return o
