"""nb378.py (step 378): no waits for the card where python only UPLOADS, for the engine of k365o.sh, k368.sh, k371.sh. Opt-in: k365on.sh, k368n.sh, k371n.sh put nb378/ on PYTHONPATH, nb378/sitecustomize.py calls after(module). Nothing on disk is edited
WHY     torch.as_tensor(..).to(dev), x.copy_(host) and torch.tensor(.., device=dev) return only when the card has done EVERYTHING queued before them. Store.t is the first such call after a step's graph is launched, so python stood there for the whole step, and then did its own work (ledgers, sampler's draws) with the card empty
CHANGED (1) pkv179k.Store.t, Store._sync, cut346.L_ (also cut365.L_): the values are copied into a NEW pinned block first, then sent with non_blocking=True. The caller may change its array at once; torch keeps the block until the copy is done (event a block, CachingHostAllocator)
        (2) pkv179k.Store.token: the constant [0, 1, 256, 257] is made once a device, not once a width and token
        (3) cut346.encode (cut365.py's too): fit_parts asked the card 'is any width 2?' though the caller has the width as a python int; the answer is given from there. Same kernel, same arguments
SAME OUTPUTS  same values, dtypes, shapes, same operations in the same order on the one stream python uses; the card runs a stream in order, so a table changed after a step is changed after that step as before. Only the moment python goes on differs, and no value depends on it
LEFT ALONE  reads that decide something: sampler's result, step statistics, state of a cut (AT, modes, errors for the driver's lines), checks; engine98t._step_t's four small uploads (the card is empty there: the sampler has just been read)
Last line '[nb378] end: ..' counts what was at work; k*n.sh fail a run without it"""
import os,sys,atexit,inspect,textwrap,linecache,numpy as np,torch
N=dict(uploads=0,bytes=0,known_widths=0,off=0);DONE=[];OFF={};FORCE=[False]      # FORCE: test378.py's CPU test
def stage(h):
    """a new pinned block with the values of the host tensor h, copied before this returns"""
    p=torch.empty(h.shape,dtype=h.dtype,pin_memory=torch.cuda.is_available());p.copy_(h);return p
def send(p,dev): return p.to(dev,non_blocking=True)
def up(h,dev):
    """h.to(dev) without waiting for the card"""
    if not FORCE[0] and torch.device(dev).type!='cuda' or h.numel()==0: return h.to(dev)
    N['uploads']+=1;N['bytes']+=h.numel()*h.element_size();return send(stage(h),dev)
def longs(x,dev): return up(torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long),dev)
def _sync(s,r,a,b):
    for d,h in((s.tab[:,r,:,a:b],s.h[:,r,:,a:b]),(s.wt[:,r],s.w[:,r])): d.copy_(up(torch.from_numpy(np.ascontiguousarray(h)),s.dev))
    s.ver[r]+=1
def off(dev):
    if dev not in OFF: OFF[dev]=torch.tensor([0,1,256,257],device=dev)
    N['off']+=1;return OFF[dev]
def again(m,f,subs,name):
    """function f of module m from its own text with subs, in m's names; its text can be read again (d371.cuts does)"""
    s=textwrap.dedent(inspect.getsource(f))
    for a,b in subs: assert s.count(a)==1,('nb378: the text has changed',name,s.count(a),a);s=s.replace(a,b)
    n=f'<nb378 {name}>';linecache.cache[n]=(len(s),None,s.splitlines(True),n);o={};exec(compile(s,n,'exec'),m.__dict__,o);g=o[f.__name__];g.__module__=m.__name__;return g
T_="    def t(s,x): return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(s.dev)\n"
S_="    def _sync(s,r,a,b): s.tab[:,r,:,a:b].copy_(torch.from_numpy(s.h[:,r,:,a:b].copy()));s.wt[:,r].copy_(torch.from_numpy(s.w[:,r].copy()));s.ver[r]+=1\n"
def same(f,s): assert inspect.getsource(f)==s,('nb378: the text has changed',f.__qualname__)
def store(m):
    S=m.Store;same(S.t,T_);same(S._sync,S_);m._nb378_off=off;S.token=again(m,S.token,(('torch.tensor([0,1,256,257],device=s.dev)','_nb378_off(s.dev)'),),'pkv179k.Store.token');S.t=lambda s,x:longs(x,s.dev);S._sync=_sync
def cuts(m):
    s="L_=lambda x,dev:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.long).to(dev)\n";same(m.L_,s);m.L_=longs;R=m.RF_;old=R.fit_parts
    new=again(R,old,(('def fit_parts(x, bits, w, group=32):','def fit_parts(x, bits, w, group, has_two):'),('    has_two = bool((bits == 2).any())\n','')),'ref163.fit_parts')
    def fit(b,x,bits,w,group):
        """bits = b in every head"""
        if m.RF_ is not R or R.fit_parts is not old: return m.RF_.fit_parts(x,bits,w,group)      # somebody else's fit: as it was
        N['known_widths']+=1;return new(x,bits,w,group,int(b)==2)
    m._nb378_fit=fit;m.encode=again(m,m.encode,(('RF_.fit_parts(y,torch.full((m,),b,','_nb378_fit(b,y,torch.full((m,),b,'),),'cut346.encode')
def after(m):
    dict(pkv179k=store,cut346=cuts)[m.__name__](m);DONE.append(m.__name__)
    if len(DONE)==1: atexit.register(report)
    print(f'[nb378] {m.__name__}: uploads without waiting for the card',flush=True)
def report(): print(f"[nb378] end: changed {DONE}; uploads {N['uploads']} ({N['bytes']/2**20:.1f} MiB), encodes that did not ask the card for the width {N['known_widths']}, constants kept on the card {N['off']}",flush=True)
