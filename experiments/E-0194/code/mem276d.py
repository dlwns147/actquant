"""mem276d.py (step 276d, MEM276=1; mem276.py with the store's real names SS, SO, and a probe that fails says so and lets the run go on): who holds the torch-allocated bytes, when the decode slice starts and at the peak. Works for every arm of refill276d.py
HOW  torch's own allocation record (python stack of every block). The live set at the slice start is the snapshot itself. For the peak: after each step, join, state cut and KV lowering the peak counter is read; when it has
     risen by 8 MiB or more, the last 60,000 events are run backwards from the present live set to the moment with most bytes. So the printed set is the true peak or a moment less than 8 MiB below it; what the counter shows above the printed sum is told as 'not named'
OWNER  the first line of the stack that is not torch's or a library's; beside it name, shape and dtype where a tensor still uses the block. Lines under 8 MiB are summed. Slower than a plain run: no speed from it. OUT.mem276.txt"""
import functools,gc,os,torch,traceback
import pkv179k as PK
A=dict(best=0,start=None,peak=None,looks=0);M8=8*2**20;G={}
def safe(f):
    @functools.wraps(f)
    def h(*a,**k):
        if A.get('dead'): return
        try: return f(*a,**k)
        except Exception: A['dead']=1;print('[mem276] THE PROBE FAILED, the run goes on\n'+traceback.format_exc(),flush=True)
    return h
def owner(fr):
    f=[x for x in fr or () if 'mem276d' not in x['filename']];own=[x for x in f if not any(k in x['filename'] for k in('-packages/','/torch/','/python3','<frozen'))];own=own or f
    return ' < '.join(f"{os.path.basename(x['filename'])}:{x['line']} {x['name']}" for x in own[:2]) if own else 'no stack'
def names():
    """address of the storage -> name by its holder"""
    d={};Z,g=G['Z'],G['g'];T=Z.T;ss=T.eng and T.eng.state_store
    def put(n,*x):
        for t in x:
            if isinstance(t,dict): put(n,*t.values())
            elif isinstance(t,(list,tuple)): put(n,*t)
            elif torch.is_tensor(t) and t.is_cuda: d.setdefault(t.untyped_storage().data_ptr(),n)
    def tr(f):
        try: f()
        except Exception as e: d[repr(e)[:80]]='-'
    st=T.st
    if st is not None: tr(lambda:put('one pool, state + KV' if hasattr(st,'buf') else 'KV pool',getattr(st,'buf',None),st.C,st.S));tr(lambda:put('state queues',getattr(st,'q',None)));tr(lambda:put('KV tables, first tokens',st.tab,st.wt,st.F));tr(lambda:put('exact KV rings',[(y.wk,y.wv) for y in st.lay.values()]))
    tr(lambda:put('state store',T.S and [{k:v for k,v in x.items() if k!='f32'} for x in T.S.values()]));tr(lambda:put('step matrix SS',getattr(ss,'SS',None)));tr(lambda:put('SO',getattr(ss,'SO',None)))
    for n in('prefill_pw','pre_codes','_ex','_pw_b','_pre_b'): tr(lambda:put('state of the last prompt',getattr(ss,n,None)))
    tr(lambda:put('conv state',[list(y.conv_states.values()) for s in ss.slices[:0] or [T.eng._cur_slice] if s for y in s.cache.layers if hasattr(y,'conv_states')]));import sys
    for m,a,n in(('state183','SC','scratch of the fused kernels'),('pre126','_PL','index tensors'),('cmp191','BUF','decoded matrix Y'),('br190','S','RSR table')):
        if m in sys.modules: tr(lambda:put(n,getattr(sys.modules[m],a) if a!='S' else sys.modules[m].S.ut))
    tr(lambda:put('model',list(T.eng.model.parameters()),list(T.eng.model.buffers())));return d
def shapes():
    d={}
    for o in gc.get_objects():
        try:
            if issubclass(type(o),torch.Tensor) and o.is_cuda:
                p=o.untyped_storage().data_ptr()
                if p not in d or o.numel()*o.element_size()>d[p][0]: d[p]=(o.numel()*o.element_size(),f'{list(o.shape)} {str(o.dtype)[6:]}')
        except Exception: pass
    return d
def table(live,total):
    N,S,q=names(),shapes(),{}
    for a,(n,f) in live.items(): k=(N.get(a) or owner(f));v=q.setdefault(k,[0,0,0,'']);v[0]+=n;v[1]+=1;(n>v[2]) and v.__setitem__(slice(2,4),[n,S.get(a,(0,'gone when printed'))[1]])
    s=sum(n for n,_ in live.values());o=[f'{total/2**20:9.1f} MiB allocated by torch, {s/2**20:.1f} in {len(live)} live blocks, {(total-s)/2**20:.1f} not named (rounding of blocks; or the peak lies elsewhere)'];r=[0,0]
    for k,(n,c,m,h) in sorted(q.items(),key=lambda x:-x[1][0]):
        if n>=M8: o.append(f'{n/2**20:9.1f} MiB {c:5d} x  largest {m/2**20:8.1f} {h:34s} {k}')
        else: r[0]+=n;r[1]+=c
    return o+[f'{r[0]/2**20:9.1f} MiB {r[1]:5d} x  owners under 8 MiB together']
def snap():
    s=torch.cuda.memory._snapshot();d=torch.cuda.current_device();return {b['address']:(b.get('requested_size',b['size']),b.get('frames')) for g in s['segments'] if g.get('device',d)==d for b in g['blocks'] if b['state']=='active_allocated'},s['device_traces'][d]
def back(live,ev):
    """live set at the moment of most bytes among the recorded events"""
    def walk(stop):
        c=dict(live);t=sum(n for n,_ in c.values());b=(t,len(ev))
        for i in range(len(ev)-1,stop-1,-1):      # undo event i -> the state before it
            e=ev[i];a=e['action']
            if a=='alloc': x=c.pop(e['addr'],None);t-=x[0] if x else 0
            elif a=='free_requested': c[e['addr']]=(e['size'],e.get('frames'));t+=e['size']
            if t>b[0]: b=(t,i)
        return c,b
    _,(t,i)=walk(0);return walk(i)[0] if i<len(ev) else dict(live)
@safe
def look():
    p=torch.cuda.max_memory_allocated()
    if A['start'] is None or p<A['best']+M8: return
    A['best']=p;A['looks']+=1;l,e=snap();A['peak']=table(back(l,e),p)
@safe
def begin():
    if A['start'] is None: A['start']=table(snap()[0],torch.cuda.memory_allocated())
def bind(Z,g):
    G.update(Z=Z,g=g);torch.cuda.memory._record_memory_history('all',context='all',stacks='python',max_entries=60000)
    import engine98i as EI;P=g['P'];i0,j0,s0,l0=P.ArenaSlice.__init__,P.ArenaSlice.join,EI.EngineI.step,PK.lowers
    def init(s,*a,**k):
        begin()
        i0(s,*a,**k)
    def after(f):
        def h(*a,**k): o=f(*a,**k);look();return o
        return h
    P.ArenaSlice.__init__,P.ArenaSlice.join,EI.EngineI.step,PK.lowers=init,after(j0),after(s0),after(l0)
    if Z.T.joint: S=g['S158'];S.convert=after(S.convert)
@safe
def finish(out):
    look();o=['AT THE SLICE START',*A['start'],f'AT THE PEAK (counter {torch.cuda.max_memory_allocated()/2**20:.1f} MiB, set taken at {A["best"]/2**20:.1f}, {A["looks"]} looks)',*(A['peak'] or ['none'])];open(out+'.mem276.txt','w').write('\n'.join(o)+'\n');print('\n'.join('[mem276] '+x for x in o),flush=True)
