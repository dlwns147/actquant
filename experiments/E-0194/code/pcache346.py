"""pcache346.py (step 346): what a prompt leaves behind (eng.prefill of the drivers of the refill family), kept as a file, so that arms 2 to n of a comparison load it. Used by hook346.py; nothing existing is edited.
WHY SLOW  6,655 tokens = 52 pieces of 128 x 24 recurrent layers, each piece a python loop over tokens in the reference state rule: 3.6 s a row, one thread. A batched prompt pass is NOT bit identical (other shapes of the matrix products), so none is built
WHAT      all that is read afterwards: the batch-1 cache (K, V with the question's signs; conv and recurrent state with their flags), last logits, the codec's parts of the prompt-end state (prefill_pw, pre_codes), the exact FP32 state (_ex),
          encode counts (d170.TC, CUR), codec positions, the driver's prompt record J.pl. On a hit the slot's sign patterns are set as the pass would have done (win179.setsign)
SMALL     levels as int8 (-0. kept as -128), row scales once in 32, products and equal tensors by name: each form is used only where it gives the same BITS back, tested when written; else raw. About 283 MB for 6,655 tokens
KEY       sha256 of prompt ids, the plan in force (its bits and weights, not its name), prompt scale if any, codec on or off, KV width while reading, PM-KVQ's first token, KVSIGN and the question group, env E<n>_*, the text of the modules the pass runs through, model path and a checksum of its weights,
          GPU name, torch / transformers versions. So arms with the same first-stage state share files; an arm that reads the prompt on another plan has its own
WHERE     E346_CACHE (default /dev/shm/aqrl_tmp/prompt_cache; 'off' = no cache). At most E346_CACHE_GB (60) in own files; nothing is stored when /dev/shm would keep < 15 GB or the machine < 40 GB. The oldest go first, only files pc346_*.bin with our mark, never one used in the last 2 h
CHECK     E346_VERIFY = n (default 1): the first n hits of a run are ALSO read the slow way and compared bit for bit, everything named above; a difference stops the run. 0 = none"""
import os,io,re,sys,time,glob,json,pickle,hashlib,types,concurrent.futures as cf,numpy as np,torch
MAGIC=b'PC346v1\n';DIR=os.environ.get('E346_CACHE') or '/dev/shm/aqrl_tmp/prompt_cache';GB=2**30
class S: fix=None;buf=None;job=None;ex=None;n=dict(hit=0,miss=0,stored=0,refused=0,removed=0,verified=0,read_s=0.,store_s=0.,bytes=0);why={}
PATHMODS=('hyb93','engine9','packed98','state98','pre126','gen98','statecodecs','chunk169','d170','dithlib170','fitref168','ref163','ls126','win179','arms','statequant','gdn126','lib97','k93')
bits=lambda x:x.reshape(-1).view({1:torch.uint8,2:torch.int16,4:torch.int32,8:torch.int64}[x.element_size()])
def eq(a,b): return a.shape==b.shape and a.dtype==b.dtype and a.device==b.device and torch.equal(bits(a),bits(b))
# ---------------------------------------------------------------- key
def digest(*x):
    h=hashlib.sha256()
    for v in x: v=v if isinstance(v,bytes) else repr(v).encode();h.update(len(v).to_bytes(8,'little'));h.update(v)
    return h.hexdigest()
def tb(x): x=torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).detach().cpu();return repr((tuple(x.shape),str(x.dtype))).encode()+x.reshape(-1).view(torch.uint8).numpy().tobytes()
def fixed(g,eng):
    """what does not change within a run"""
    import transformers;m=eng.model;F=[]
    for n,x in sorted(sys.modules.items()):
        f=getattr(x,'__file__',None)
        if f and f.endswith('.py') and n.split('.')[0].startswith(PATHMODS) and os.path.exists(f): F.append((n,hashlib.md5(open(f,'rb').read()).hexdigest()))
    f=sys.modules.get(type(m).__module__);f and F.append(('model',hashlib.md5(open(f.__file__,'rb').read()).hexdigest()))
    total=lambda v:sum(u.long().sum() for u in bits(v).split(1<<26));q=[(n,tuple(t.shape),str(t.dtype),total(t.detach())) for n,t in [*m.named_parameters(),*m.named_buffers()] if t.numel() and t.element_size() in(1,2,4) and t.device.type!='meta'];c=torch.stack([v[3].to(eng.dev) for v in q]).cpu().tolist()
    env=sorted((k,v) for k,v in os.environ.items() if re.match(r'E\d+[A-Z]*_',k) and not re.match(r'E(346|300|285|194)_|E93_MF$|E168_PLAN$|E191_CMP$|E180_FUSE$',k))
    return digest(F,env,str(getattr(m.config,'_name_or_path','')),[(*v[:3],s) for v,s in zip(q,c)],str(m.dtype),torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',torch.__version__,transformers.__version__)
def key(g,eng,ids,r):
    J,W9,d170=g['J'],g['W9'],g['d170'] if 'd170' in g else sys.modules['d170'];x=J.rows[r];j=x['meta']['j'];S.fix=S.fix or fixed(g,eng);base=eng.state_store.base;V=g.get('V2');first=V is None or V.U.lz[r]
    k=('A',id(base.plan)) if first else 'B'
    if k not in S.why: S.why[k]=digest(*(b for q in sorted(base.plan) for z in(0,1) for b in [repr(q).encode()+tb(base.plan[q][z])])) if first else digest(open(os.environ['E194_PLANB'],'rb').read())
    ph=None
    if 'JT' in g: ph=J.ph if j in g['JT'] else None
    elif g['SPEC'].get('codec')=='comp': ph=torch.as_tensor(np.asarray(g['C'].Z['ph']))
    if ph is not None and bool((ph==1).all()): ph=None
    return digest(S.fix,np.asarray(ids,np.int64).tobytes(),S.why[k],None if ph is None else tb(ph),bool(g['T'].ex[r]),W9.w0(x),j=='PMK',W9.S.sign,x['group'] if W9.S.sign else None,d170.DM,g['chunk169'].CK['on'],base.group)
# ---------------------------------------------------------------- what is kept
def snap(g,eng,out,r):
    J,d170,ss=g['J'],sys.modules['d170'],eng.state_store;p,nl=eng.model._statequant_positions
    return dict(out=out,pw=ss.prefill_pw,pre=ss.pre_codes,ex=dict(ss._ex),exb=ss._exb,TC=dict(d170.TC),CUR=dict(d170.CUR),pl=J.pl[r].clone(),pos={q:p[q] for q in range(nl) if not isinstance(p,dict) or q in p})
def put(g,eng,b,r):
    J,d170,ss=g['J'],sys.modules['d170'],eng.state_store;p,_=eng.model._statequant_positions;ss.prefill_pw,ss.pre_codes,ss._exb=b['pw'],b['pre'],b['exb'];ss._ex.clear();ss._ex.update(b['ex']);d170.TC.clear();d170.TC.update(b['TC']);d170.CUR.clear();d170.CUR.update(b['CUR']);J.pl[r]=b['pl']
    for q,v in b['pos'].items(): p[q]=v
    h=sys.modules.get('hyb93b')
    if h is not None: h._State.active=None
    g['W9'].S.sign and g['W9'].setsign(r);return b['out']
class Pick(pickle.Pickler):
    def __init__(s,f): super().__init__(f,protocol=4);s.T=[];s.i={}
    def persistent_id(s,x):
        if not torch.is_tensor(x): return None
        if id(x) not in s.i: s.i[id(x)]=len(s.T);s.T.append(x)
        return s.i[id(x)]
class Unpick(pickle.Unpickler):
    def __init__(s,f,T): super().__init__(f);s.T=T
    def persistent_load(s,i): return s.T[i]
def i8(x): y=x.to(torch.int8);return torch.where((x==0)&torch.signbit(x),torch.full_like(y,-128),y)
def i8b(y): x=y.float();return torch.where(y==-128,torch.full_like(x,-0.),x)
def forms(T,b):
    """[(form, info, tensor to write or None)] of every tensor"""
    F=[None]*len(T);ix={id(t):i for i,t in enumerate(T)};f32=[i for i,t in enumerate(T) if t.dtype==torch.float32 and t.numel()>=4096]
    for v in b['pre'].values():
        o,z,rf,c=v[:4];q=[ix.get(id(t)) for t in(o,z,rf,c)]
        if None not in q and len(set(q))==4 and o.dtype==torch.float32 and eq((rf*c)*z,o): F[q[0]]=('prod',q[1:],None)
    arg={i for f in F if f for i in f[1]}      # factors of a product keep their own bytes: no circle
    if f32:      # equal tensors: by a sum of the bits first, then for sure
        n=max(T[i].numel() for i in f32);w=torch.arange(1,n+1,device=T[f32[0]].device)*0x5DEECE66D+11;same={}
        for i,h in zip(f32,torch.stack([(bits(T[i]).long()*w[:T[i].numel()]).sum() if T[i].device==w.device else w[0]*0+i for i in f32]).cpu().tolist()): same.setdefault((h,T[i].shape),[]).append(i)
        for G in same.values():
            a=next((i for i in G if F[i] is not None),G[0])
            for i in G:
                if i!=a and F[i] is None and i not in arg and eq(T[a],T[i]): F[i]=('same',a,None)
    for i,t in enumerate(T):
        if F[i] is not None: continue
        if i in f32:
            if t.shape[-1]%32==0 and eq(t[...,::32].contiguous().repeat_interleave(32,-1),t): F[i]=('t32',None,t[...,::32]);continue
            if bool((t.abs()<=127).all()):
                y=i8(t)
                if eq(i8b(y),t): F[i]=('i8',None,y);continue
        F[i]=('raw',None,t)
    return F
def order(t):
    """places of the axes from the widest stride to the narrowest: memory in the tensor's own order"""
    p=sorted(range(t.dim()),key=lambda k:(-t.stride(k),k));u=t.permute(p) if t.dim() else t;return (p if u.is_contiguous() else list(range(t.dim())))
def staging(n):
    if S.job is not None: S.job.result();S.job=None
    if S.buf is None or S.buf.numel()<n: S.buf=None;S.buf=torch.empty(int(n*1.05)+4096,dtype=torch.uint8,pin_memory=torch.cuda.is_available())
    return S.buf
def pack(b):
    """-> header bytes, number of data bytes; data lie in the staging buffer"""
    f=io.BytesIO();p=Pick(f);p.dump(b);T=p.T;M=[];W=[];o=0
    for t,(k,a,x) in zip(T,forms(T,b)):
        if x is None: M.append(dict(k=k,a=a));continue
        q=order(x);y=(x.permute(q) if x.dim() else x).contiguous();n=y.numel()*y.element_size();M.append(dict(k=k,o=o,n=n,s=tuple(y.shape),q=q,t=str(y.dtype)[6:],d=t.device.type));W.append((o,n,y));o+=-(-n//64)*64
    B=staging(o)
    for a,n,y in W:
        if n: B[a:a+n].copy_(y.reshape(-1).view(torch.uint8),non_blocking=True)
    torch.cuda.is_available() and torch.cuda.synchronize();return pickle.dumps(dict(meta=M,tree=f.getvalue(),bytes=o)),o
def unpack(h,B,dev):
    M=h['meta'];G=B[:h['bytes']].to(dev);T=[None]*len(M)
    def get(i):
        m=M[i]
        if T[i] is not None: return T[i]
        k=m['k']
        if k=='same': x=get(m['a']).clone()
        elif k=='prod': z,rf,c=(get(q) for q in m['a']);x=(rf*c)*z
        else:
            y=(G if m['d']!='cpu' else B)[m['o']:m['o']+m['n']];y=(y.clone() if m['d']=='cpu' else y).view(getattr(torch,m['t'])).reshape(m['s']);q=m['q'];y=y.permute([q.index(a) for a in range(len(q))]) if q else y
            x=i8b(y) if k=='i8' else y.contiguous().repeat_interleave(32,-1) if k=='t32' else y
        T[i]=x;return x
    for i in range(len(M)): get(i)
    return Unpick(io.BytesIO(h['tree']),T).load()
# ---------------------------------------------------------------- files
def own():
    o=[]
    for f in glob.glob(os.path.join(glob.escape(DIR),'pc346_*.bin')):
        try:
            a=os.stat(f)
            with open(f,'rb') as h: m=h.read(len(MAGIC))==MAGIC
            if m and a.st_uid==os.getuid(): o.append((a.st_mtime,a.st_size,f))
        except OSError: pass
    return sorted(o)
def avail(): return int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1])*1024
def room(n):
    """space for n more bytes, oldest own files out if need be"""
    F=own();have=sum(v[1] for v in F);lim=float(os.environ.get('E346_CACHE_GB','60'))*GB;now=time.time()
    st=os.statvfs(DIR);fr=st.f_bavail*st.f_frsize;ok=lambda:have+n<=lim and fr-n>=15*GB and avail()-n>=40*GB
    while not ok() and F and now-F[0][0]>7200:
        t,z,f=F.pop(0)
        try: os.unlink(f);S.n['removed']+=1
        except OSError: pass
        have-=z;fr+=z
    return ok()
def write(k,h,n,B):
    f=os.path.join(DIR,f'pc346_{k}.bin');t=os.path.join(DIR,f'pc346_{k}.{os.getpid()}.tmp')
    try:
        with open(t,'wb',buffering=0) as o:
            for m in(MAGIC+len(h).to_bytes(8,'little')+h,B[:n].numpy()):
                m=memoryview(m).cast('B');a=0
                while a<len(m): a+=o.write(m[a:a+(1<<26)])
        os.replace(t,f)
    except OSError as e:
        print(f'[c346] prompt cache: not written ({e})',flush=True);S.n['refused']+=1
        if os.path.exists(t): os.unlink(t)      # our own unfinished file
def load(k,dev):
    f=os.path.join(DIR,f'pc346_{k}.bin')
    try:
        with open(f,'rb',buffering=0) as o:
            if os.fstat(o.fileno()).st_uid!=os.getuid() or o.read(len(MAGIC))!=MAGIC: return None      # another user's file is never unpickled
            n=int.from_bytes(o.read(8),'little');h=b''
            while len(h)<n: c=o.read(n-len(h));assert c,'short file';h+=c
            h=pickle.loads(h);B=staging(h['bytes']);v=memoryview(B[:h['bytes']].numpy()).cast('B');a=0
            while a<len(v): c=o.readinto(v[a:a+(1<<26)]);assert c,'short file';a+=c
        os.utime(f)
    except FileNotFoundError: return None
    return unpack(h,B,dev)
lay=lambda t:[k for k,n in zip(t.stride(),t.shape) if n>1]
def differ(a,b,w='',seen=None):
    """first place where two trees are not the same, bit for bit; None"""
    seen=set() if seen is None else seen
    if torch.is_tensor(a) or torch.is_tensor(b): return None if torch.is_tensor(a) and torch.is_tensor(b) and eq(a,b) and lay(a)==lay(b) else w or 'root'
    if type(a) is not type(b): return w+f' {type(a).__name__} {type(b).__name__}'
    if id(a) in seen: return None
    if isinstance(a,dict): seen.add(id(a));return w+' keys' if list(a)!=list(b) else next((d for k in a for d in [differ(a[k],b[k],f'{w}[{k!r}]',seen)] if d),None)
    if isinstance(a,(list,tuple)): seen.add(id(a));return w+' length' if len(a)!=len(b) else next((d for i,(x,y) in enumerate(zip(a,b)) for d in [differ(x,y,f'{w}[{i}]',seen)] if d),None)
    if hasattr(a,'__dict__') and not isinstance(a,(type,types.FunctionType,types.ModuleType)): seen.add(id(a));return differ(vars(a),vars(b),w+'.'+type(a).__name__,seen)
    return None if a is b or a==b else w
def wrap(g,eng):
    """eng.prefill with the cache before it"""
    pf=eng.prefill
    if DIR=='off': return
    try: os.makedirs(DIR,exist_ok=True)
    except OSError as e: print('[c346] prompt cache off:',e,flush=True);return
    S.ex=S.ex or cf.ThreadPoolExecutor(1);S.fix=None;S.why.clear();left=[int(os.environ.get('E346_VERIFY','1'))]
    @torch.no_grad()
    def prefill(ids,*a,**q):
        J=g['J'];r=g['RF'].slot
        if a or q or not hasattr(J,'pl') or bool(J.pl[r].any()): S.n['refused']+=1;return pf(ids,*a,**q)
        t=time.time();k=key(g,eng,ids,r);b=load(k,eng.dev)
        if b is not None:
            S.n['hit']+=1;S.n['read_s']+=time.time()-t
            if left[0]>0:
                left[0]-=1;c=snap(g,eng,pf(ids),r);d=differ(c,b)
                if g['W9'].S.sign:
                    u=[x[r].clone() for D in(g['W9'].S.DK,g['W9'].S.DV) for x in D];put(g,eng,b,r);v=[x[r] for D in(g['W9'].S.DK,g['W9'].S.DV) for x in D];d=d or (None if all(torch.equal(x,y) for x,y in zip(u,v)) else 'sign patterns')
                assert d is None,('prompt cache: the file is not what the pass gives',d,k);S.n['verified']+=1;print(f'[c346] prompt cache: row in slot {r} read both ways, everything the same bit for bit',flush=True)
            return put(g,eng,b,r)
        S.n['miss']+=1;out=pf(ids);t=time.time()
        try:
            h,n=pack(snap(g,eng,out,r))
            if room(n+len(h)): S.job=S.ex.submit(write,k,h,n,S.buf);S.n['stored']+=1;S.n['bytes']+=n
            else:
                S.n['refused']+=1;S.n['refused']==1 and print('[c346] prompt cache: no room (limits in pcache346.py), prompts are not kept',flush=True)
        except (pickle.PicklingError,TypeError,AttributeError) as e: S.n['refused']+=1;S.n['refused']==1 and print('[c346] prompt cache: cannot keep this pass:',repr(e)[:300],flush=True)
        S.n['store_s']+=time.time()-t;return out
    eng.prefill=prefill
def report(): n=S.n;S.job is not None and S.job.result();print(f"[c346] prompt cache {DIR}: hits {n['hit']} ({n['read_s']:.1f} s to load), passes run {n['miss']}, kept {n['stored']} ({n['bytes']/GB:.2f} GB, {n['store_s']:.1f} s), not kept {n['refused']}, old own files removed {n['removed']}, hits also read the slow way {n['verified']}",flush=True)
