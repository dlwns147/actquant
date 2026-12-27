"""peak146n.py (step 146, repair of partner p76) = peak146.py (text read at run time, hash pinned, not edited) with NO decoded copy at any step: every read of the whole text goes from the packed tensors, P146N_BLK (1) neighbouring blocks of one width at a time.
EVERY step n (state of the memory between steps, n tokens cached) -> OUT.p146n.npz, one entry a step:
  ledger; held = requested bytes of the tensors the ledger charges for; req = torch's requested_bytes.current - its value before the prompt (model, plans, tables of the engine = base); alloc = the same of memory_allocated;
  work = peak of memory_allocated inside the step above its start (forward and read; in a step that packs a block, or converts, also every event of it; the bit checks between events are left out); sec
other = req - held = all that lives across steps outside the ledger. persistent = req - reference, the reference being the SMALLEST other seen from the second step on, for the steps before and after the conversion apart, the later one never above the earlier: anything above it counts as growth. PM-KVQ: the ledger charges the exact first token's rows (32,768 B) from the start; while a layer is at 16 bit they lie inside block 0: 'early' = bytes charged and not yet held, taken off before the comparison. Reported: steps with held != ledger, persistent != ledger, held or persistent > cap (must be 0; the last token's state is told by its tensors only, event 'stored'), every value other takes, by name (allocator history + gc)
The index tables of the torch-side state coder (pre126._plan, int64, 102 MB for U8, 71 MB for HX1017) are needed only at the prompt and at the conversion: dropped after each use (P146N_KEEP=1: kept, as in peak146.py). They were most of peak146's 'rest'. The sign table of the 2-bit code (256 KB, constant) is made before the base and told
get() a layer and a block at a time, and the grouped read, against the accuracy run's values (P146_UNIT=8 coding): values that differ, largest difference, by width.   OUT.p146.json as peak146.py + key 'n'.   peak146n.py cpu146"""
import os,sys,hashlib
def text_n():
    F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'peak146.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='b8cf659f3c44f84b7742cb3a37a698cf',('peak146.py has changed',h);a='    if not Z.meas:\n        if i not in Z.sh';i=s.index(a);j=s.index("    m=torch.full((H,4,1)",i);assert s.count(a)==1;s=s[:i]+s[j:]
    for a,b in(("def attend(qr,","def attend1(qr,"),
        ("    if not Z.meas: f();return\n    a=stored();reset();f();sync();q=peak();","    a=stored();reset();f();sync();q=peak();KEEP or PR._PL.clear();Z.pk=max(Z.pk,q);"),
        ("    if Z.meas: sync();q=peak();b=stored();Z.ev.append(","    sync();q=peak();Z.pk=max(Z.pk,q)\n    if Z.mb: b=stored();Z.ev.append("),
        ("    assert len(Z.kv)==16*(t//128) if t>d0 else True\n","    assert len(Z.kv)==16*(t//128) if t>d0 else True\n    KEEP or PR._PL.clear();reset()      # what the checks used is not part of the step\n"),
        ("            Z.meas=eng._target(n+1)","            Z.meas=True;Z.mb=eng._target(n+1)"),
        ("            if Z.meas: Z.sh.clear();Z.fx,Z.fixed=quiet();reset()\n            y=Z.Y;Z.Y=None;o=st(sl,toks,m)\n","            between(n)\n            if Z.mb: Z.fx,Z.fixed=quiet()\n            y=Z.Y;Z.Y=None;Z.a0=alloc();Z.pk=0;reset();o=st(sl,toks,m);stepend(n+1)\n"),
        ("        Z.base=alloc();pf,st=","        KEEP or PR._PL.clear();had();Z.base=alloc();Z.base_r=reqb();Z.ptr0=ptrs();hist(True);pf,st="),
        ("sl.views.clear();gc.collect();cu and torch.cuda.empty_cache();Z.t0=time.time()","sl.views.clear();KEEP or PR._PL.clear();gc.collect();cu and torch.cuda.empty_cache();Z.t0=time.time()"),
        ("            if not ok: x=g.float();Z.bad.append((what,ro,i,b,","            single(i,ro,b,y)\n            if not ok: x=g.float();Z.bad.append((what,ro,i,b,"),
        ("def finish(out):\n    C.finish(out);","def finish(out):\n    C.finish(out);endreads();nn=report(out);"),
        ("json.dump(dict(rid=","json.dump(dict(n=nn,rid="),
        ("    print('[p146] '+('ALL CHECKS PASS' if","    print('[p146n] '+('ALL CHECKS PASS' if"),
        ("if CPUT: import cpu146;cpu146.go(sys.modules['__main__'])\n",NEW+"if CPUT: import cpu146n;cpu146n.go(sys.modules['__main__'])\n")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s
NEW=r'''# ---------------------------------------------------------------- peak146n
import traceback
import pre126 as PR
KEEP=os.environ.get('P146N_KEEP')=='1';BLK=int(os.environ.get('P146N_BLK','1'));PLANT=os.environ.get('P146N_PLANT','')
Z.pk=0;Z.mb=False;Z.a0=0;Z.base_r=0;Z.S=[];Z.nm={};Z.gd={};Z.fr={};Z.ptr0={};Z.Y=None;Z.leak=[];Z.rec=False;Z.tb=0.
def had():
    """the 256 x 256 table of the signed 2-bit code: one constant for all rows and lengths, made at its first use; here before the base, so that it is not read as growth"""
    h=EF.HP.hadamard(D,torch.zeros(1,device=Z.eng.dev).device);Z.had=h.numel()*h.element_size();print(f'[p146n] in the base, not in the ledger: sign table of the 2-bit code {Z.had} B',flush=True)
def live():
    """CPU stand-in for the allocator's count: storages of all tensors gc sees"""
    return {t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in gc.get_objects() if type(t) in(torch.Tensor,torch.nn.Parameter) and t.numel() and t is not Z.Y}      # Z.Y: a check's copy, on the host in the GPU run
def reqb():
    if not cu: return sum(live().values())
    return torch.cuda.memory_stats_as_nested_dict()['requested_bytes']['all']['current']
def blocks(): return {b['address']:b for g in torch.cuda.memory_snapshot() for b in g['blocks'] if 'address' in b and b['state'].startswith('active')} if cu else {p:dict(requested_size=n,size=n,frames=[]) for p,n in live().items()}
def ptrs(): return {p:b['requested_size'] if b.get('requested_size') else b['size'] for p,b in blocks().items()}
def hist(on):
    if cu and on!=Z.rec: Z.rec=on;torch.cuda.memory._record_memory_history('state' if on else None,**(dict(context='state',stacks='python') if on else {}))
def owner(t,depth=5):
    """a path of names that holds the tensor"""
    o=[];c=t;seen=set()
    for _ in range(depth):
        seen.add(id(c));R_=[r for r in gc.get_referrers(c) if id(r) not in seen and type(r).__name__ not in('frame','list_iterator') and not(isinstance(r,(list,dict)) and id(r) in Z.mine)];h=None
        for r in sorted(R_,key=lambda r:(not isinstance(r,dict),isinstance(r,(list,tuple)))):
            if isinstance(r,dict): k=next((k for k,v in r.items() if v is c),None);h=(r,f'[{str(k)[:40]}]')
            elif isinstance(r,(list,tuple)): h=(r,'[]')
            elif type(r).__name__=='cell': h=(r,'(closure)')
            else: k=next((k for k,v in getattr(r,'__dict__',{}).items() if v is c),'?');h=(r,f'{type(r).__name__}.{k}')
            break
        if h is None: break
        o.append(h[1]);c=h[0]
        if isinstance(c,dict) and '__name__' in c: o.append('module '+str(c['__name__']));break
    return ' < '.join(o)
def named():
    """[what, tensors, requested bytes] of everything that is neither base nor in the ledger, largest first"""
    gc.collect();B=blocks();H_={p for ts in held().values() for p,_ in stor(ts)};bz=lambda p:B[p]['requested_size'] if B[p].get('requested_size') else B[p]['size'];X=[p for p in B if Z.ptr0.get(p)!=bz(p) and p not in H_];T_={}
    for t in gc.get_objects():
        if type(t) in(torch.Tensor,torch.nn.Parameter) and t.numel() and (not cu or t.is_cuda): T_.setdefault(t.untyped_storage().data_ptr(),t)
    kn={};ss=Z.eng.state_store
    for w,v in(('step scratches (logical state, its copy, matrix before the write)',[getattr(ss,'SSf',None),getattr(ss,'SOf',None),C.BUF.get('Y')]),('GDN convolution state',[x for i in Z.eng.rec for x in Z.sl.cache.layers[i].conv_states.values()]),('statistics',[t for v in C.CS.values() for t in v[1:]]+[BN.S.st,getattr(J,'pl',None)]),('index tables of the torch-side state coder (pre126._plan)',[t for v in PR._PL.values() for u in v.values() for t in u]),('PLANTED',Z.leak)):
        for t in v:
            if torch.is_tensor(t) and t.numel(): kn.setdefault(t.untyped_storage().data_ptr(),w)
    G_={};Z.mine={id(T_),id(kn),id(B)}
    for p in X:
        f=B[p].get('frames') or Z.fr.get(p) or [];f=[q for q in f if q['filename'].endswith('.py') and '/torch/' not in q['filename']];Z.fr[p]=f;at=' < '.join(f"{os.path.basename(q['filename'])}:{q['line']} {q['name']}" for q in f[:3]);t=T_.get(p);k=kn.get(p) or f"{tuple(t.shape) if t is not None else 'no tensor object'} {str(t.dtype)[6:] if t is not None else ''} | {at}";g=G_.setdefault(k,[0,0,None]);g[0]+=1;g[1]+=B[p]['requested_size'] if B[p].get('requested_size') else B[p]['size'];g[2]=None if k in kn.values() else t if g[2] is None else g[2]
    R_=sorted(G_.items(),key=lambda v:-v[1][1]);return [[k+(' | held by '+owner(t) if t is not None and i<12 else ''),n,b] for i,(k,(n,b,t)) in enumerate(R_)]
def between(n):
    """before the step that reads token n: what lives between steps"""
    if PLANT=='dense' and n>Z.p+300: Z.leak[:]=[torch.zeros(int(Z.sl.done[0])*1024,dtype=BF,device=Z.eng.dev)]
    h=sum(sizes()[0].values());r=reqb()-Z.base_r;a=alloc()-Z.base;now=time.time();Z.S.append([n,Z.L.now(),h,r,a,0,now-(Z.tb or now),32768-sum(t.numel()*t.element_size() for t in Z.first.values()) if Z.j=='PMK' else 0]);Z.tb=now;o=r-h
    if len(Z.S)>1 and o not in Z.nm and len(Z.nm)<8: Z.nm[o]=dict(n=n,blocks=[],pend=1)
    if len(Z.S)>1 and Z.nm.get(o,{}).get('pend'): Z.nm[o]=dict(n=n,blocks=named())
    hist(len(Z.S)<3 or bool(Z.L.x and near(n)))
def near(n):
    """a conversion may come in this step"""
    return Z.eng._target(n+1)>Z.sl.done[0]
def stepend(n): Z.pk=max(Z.pk,peak());Z.S[-1][5]=max(0,Z.pk-Z.a0) if cu else 0
def run_(i,role,nb):
    """neighbouring blocks of one kind, BLK at most; block 0 alone where the first token is kept apart"""
    g=[]
    for b in range(nb):
        x=Z.kv[i,role,b];k=(x.w,x.sg)
        if g and len(g)<BLK and kd_==k and not(g[0]==0 and (i,role) in Z.first): g.append(b);continue
        if g: yield g
        g=[b];kd_=k
    if g: yield g
def getm(i,role,g):
    x=dec([Z.kv[i,role,b] for b in g])
    if g[0]==0 and (i,role) in Z.first: x[0][:,0]=Z.first[i,role]
    return x.transpose(0,1).reshape(H,-1,D)
def attend(qr,Ly,meta,done,lens,sc,nsp):
    """peak146's read with groups of blocks: a running softmax, nothing kept"""
    i=Ly.li;d=Z.sl.done.get(0,0);n=Z.n_read+1;q=qr[0].view(H,4,D);p=torch.arange(d,n,device=q.device)%EF.W;assert 0<n-d<=EF.W;m=torch.full((H,4,1),float('-inf'),device=q.device);l=torch.zeros_like(m);o=torch.zeros(H,4,D,device=q.device)
    for g in [None,*run_(i,'K',d//128)]:
        e=(q@(Ly.wk[0][:,p] if g is None else getm(i,'K',g)).float().transpose(1,2))*sc;x=torch.maximum(m,e.amax(-1,keepdim=True));a=(m-x).exp();u=(e-x).exp();l=l*a+u.sum(-1,keepdim=True);o=o*a+u@(Ly.wv[0][:,p] if g is None else getm(i,'V',g)).float();m=x
    return (o/l).reshape(1,16,D)
def gd(tag,x,role,g,y):
    k=f"{tag}, {x.w} bit{' signed' if x.sg else ''}, {role}";v=Z.gd.setdefault(k,[0,0,0.,0.,0.]);e=(g.float()-y.float());v[0]+=e.numel();v[1]+=int((e!=0).sum());v[2]=max(v[2],float(e.abs().max()));v[3]+=float(e.double().square().sum());v[4]+=float(y.double().square().sum())
def single(i,ro,b,y): gd('one layer, one block',Z.kv[i,ro,b],ro,get(i,ro,b).cpu(),y)
def endreads():
    """all blocks at the end: the read of the run, and one at a time, against the eight-layer decode (= the accuracy run's value, checked when each was written)"""
    nb=int(Z.sl.done[0])//128;Q_={}
    for ro in 'KV':
        W_=[getu(ro,b).cpu() for b in range(nb)]
        for z,i in enumerate(Z.att):
            Q_[i,ro]=torch.cat([w[z] for w in W_],1) if nb else None
            for g in run_(i,ro,nb):
                x=getm(i,ro,g).cpu().reshape(H,len(g),128,D)
                for c,b in enumerate(g): gd(f'read of this run, up to {BLK} blocks',Z.kv[i,ro,b],ro,x[:,c],W_[b][z])
    for i in Z.att:      # the whole read against one dense softmax over those values
        Ly=Z.sl.cache.layers[i];d=128*nb;p=torch.arange(d,Z.n_read+1)%EF.W;q=torch.randn(1,16,D,generator=torch.Generator().manual_seed(int(i)))*.1;k,v=(torch.cat([Q_[i,ro].float()]*(nb>0)+[(Ly.wk if ro=='K' else Ly.wv)[0].cpu()[:,p].float()],1) for ro in 'KV');z=(torch.softmax(q.view(H,4,D)@k.transpose(1,2)*.25,-1)@v).reshape(1,16,D);y=attend(q.to(Z.eng.dev),Ly,None,None,None,.25,1).cpu();e=float((y-z).norm()/z.norm());Z.rd=max(Z.rd,e);tally('read of the packed blocks = dense softmax over the accuracy run\'s values within 1e-2',e<1e-2)
def report(out):
    hist(False);A=np.array(Z.S,dtype=np.float64);n,led,h,r,a,w=A[:,:6].astype(np.int64).T;sec=A[:,6];ear=A[:,7].astype(np.int64);A=None;led0=led;led=led-ear;s=slice(1,None);oth=(r-h);aft=n>=(Z.L.sx or Z.end);bf_=oth[s][~aft[s]];r0=int((bf_ if len(bf_) else oth[s]).min());r1=min(r0,int(oth[aft].min())) if aft.any() else r0;ref=np.where(aft,r1,r0);per=r-ref;C_=Z.M;at=lambda v,k=None:dict(max=int(v[s].max()),n=int(n[s][int(v[s].argmax())]))
    R_=dict(early_steps=int((ear>0).sum()),early_max=int(ear.max()),blk=BLK,keep=KEEP,sign_table=Z.had,cap=C_,steps=len(n)-1,ref=[r0,r1],held_max=at(h),persistent_max=at(per),alloc_max=at(a),room_min=int((C_-per[s]).min()),work_max=at(w),held_ne_ledger=int((h!=led).sum()),persistent_ne_ledger=int((per[s]!=led[s]).sum()),persistent_diff=[int((per-led)[s].min()),int((per-led)[s].max())],held_over_cap=int((h>C_).sum()),persistent_over_cap=int((per[s]>C_).sum()),
        others=[dict(bytes=int(v),steps=int((oth[s]==v).sum()),first=int(n[s][oth[s]==v][0]),last=int(n[s][oth[s]==v][-1]),blocks=Z.nm.get(int(v),{}).get('blocks')) for v in dict.fromkeys(oth[s].tolist())][:40],levels=len(set(oth[s].tolist())),reads={k:dict(values=v[0],differ=v[1],largest=v[2],relative=(v[3]/max(v[4],1e-300))**.5) for k,v in sorted(Z.gd.items())},sec=[float(np.median(sec[1:200])),float(np.median(sec[-200:]))],work_by_n=[[int(n[i]),int(w[i])] for i in range(1,len(n)-1,max(1,len(n)//24))])
    np.savez_compressed(out+'.p146n.npz',n=n,ledger=led0,early=ear,held=h,req=r,alloc=a,work=w,sec=sec,ref=ref,cap=C_)
    if n.tolist()!=list(range(Z.p,Z.end-1)): Z.bad.append(('steps are missing',len(n),Z.p,Z.end))
    for k in('held_ne_ledger','held_over_cap','persistent_over_cap'): R_[k] and Z.bad.append((k,R_[k]))
    q=lambda d:f"{d['max']} at {d['n']}";print(f"[p146n] {R_['steps']} steps, cap {C_}: most held {q(R_['held_max'])}, most persistent beyond the constant part {q(R_['persistent_max'])}, least room {R_['room_min']};{' first-token rows charged before they are held apart: up to '+str(R_['early_max'])+' B in '+str(R_['early_steps'])+' steps;' if R_['early_steps'] else ''} steps held != ledger {R_['held_ne_ledger']}, persistent != ledger {R_['persistent_ne_ledger']} {R_['persistent_diff']}, held > cap {R_['held_over_cap']}, persistent > cap {R_['persistent_over_cap']}; most working memory in a step {q(R_['work_max'])}; constant part before / after the conversion {R_['ref'][0]} / {R_['ref'][1]}; seconds a step, start / end {R_['sec'][0]:.3f} / {R_['sec'][1]:.3f}",flush=True)
    for o in R_['others'][:8]:
        print(f"[p146n] outside the ledger, across steps: {o['bytes']} B in {o['steps']} steps, {o['first']} to {o['last']}",flush=True)
        if o['blocks'] is not None: u=o['unnamed']=o['bytes']-sum(b for _,_,b in o['blocks']);print(f'[p146n]    named below {o["bytes"]-u} B; rest {u} B (below 0: tensors of the base freed since; above 0: not named)',flush=True);u>0 and cu and Z.bad.append(('outside the ledger without a name',u,o['first']))
        for k,c,b in (o['blocks'] or [])[:14]: print(f'[p146n]    {b} B in {c}: {k}'[:420],flush=True)
    for k,v in R_['reads'].items(): print(f"[p146n] {k}: {v['differ']} of {v['values']} values differ from the accuracy run's, largest {v['largest']:.4g}, relative norm {v['relative']:.2e}",flush=True)
    return R_
'''
if __name__!='__main__': raise ImportError('a program, not a module')
_tn=text_n();exec(compile(_tn,'peak146n(peak146.py)','exec'),globals())
