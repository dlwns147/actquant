"""refill162c.py (step 162 c) = refill162b.py + the drivers joint164.py (a width per KV head and role) and joint164m.py (the same with middle widths of the state); packed store for these two: joint164p.py --base refill162c.py (pkv164.py; run162c.sh). refill162b.py = refill162.py + the drivers joint161.py (own widths A2, extra loss) and joint159m.py (middle widths) + end-rule rows (hist, t_b) + finished rows kept on the node (RF_SAVE) and taken up again + runs under joint163.py (packed KV store).
The drivers joint159.py / joint161.py / joint159m.py / joint164.py / joint164m.py / joint144.py / joint138.py with REFILL: a spec may hold more rows than slots (MF); a row that ends gives its slot to the next waiting row before the next step. Nothing is edited:
the driver's text is read at run time (joint159.text(), or the file) and changed at the places in text(); br185.main's loop is written out again in serve() / main185() (the reference is cpu162c.py: same tokens, records and files as br185.main).
  spec: as the driver's; head 'mf' = slots (env RF_MF wins; default 50), never more than rows. meta.len0 (length of the original's answer) in ALL rows: longest first; else the order of the spec. Outputs are in the order of the spec
WHAT IS BOUND TO A SLOT IN THE OLD DRIVERS, and what happens to it here when row i leaves slot r (harvest) and the next one comes (renew):
  counters of the kernels   C.CS, W.cs, W.st, W.cnt, BN.S.st: added up a slot in the captured graph -> copied to row i, set to 0 in place
  br190 / sw194 bookkeeping active, writes, done, kind, sw, total: a row used to retire at the step AFTER its end, seen by its empty slot; with a refill the slot is not empty -> retired at its end (same counts)
  pending checks            W.pend, U.pend (kernel decode in the first step after a conversion): would be held against the NEW row when the old one ended on its conversion -> dropped, as the old drivers do for an ended row
  ledgers                   J.led, by, n2, nd, pw, ks, pl, nc, last, T.err, J.sh / gone: ONE start for all rows ('if not J.led', 'if not J.nst') -> a ledger for each row that has none at its first step; table entries at the prompt's end only for these
  lists by slot             rows, j, plen, ex, xs, M of install(), the kinds of two139u (U.lz, its rows and its prompt counter), J.rows (= the key of the 2-bit code's signs): changed in place
  sizes                     arena length, ledger width: from ALL rows, not the first MF
  extra loss (161, 164)     XL.m, on, off, want, acc, smp: as the counters; every row must have the same loss (res), so its factors stay
  KV units (164)            widths, tokens and lowerings live in the row's ledger: nothing of their own in a slot; ledger class of a kept row = with or without units
  middle stores (159m, 164m)state159b.X.at, arr, err and every X.M store: as the end store
  stores                    both state stores, FP32 slab, gates (X.hb), second KV arena: cleared; first arena, window, conv state, meta, encode count TT: written by the engine's own join
  sampling                  a generator a row, seeded by the row; end rule and limit a row
At the end everything is put back under row numbers of the spec (restore) and the driver's own finish() checks and writes it.
SAME AS THE OLD DRIVER: with rows <= slots the run is the old one. With more, a row = the same row in the same slot of an old batch with the same number of slots and the same arena length (Tmax), bit for bit as far as a row does not feel its neighbours' values (smoke s162*, s162m, s162x); the number of slots changes last digits as before, so arms to be compared need the same mf.
SAVING  RF_SAVE=DIR (node-local, set by run162c.sh): every row that ends is written there at once (one small file: its text, step records and all records finish() needs). The same command with the same DIR takes these rows as done, runs the others only (in as many slots as rows are left, at most mf) and writes the whole output; finish() then checks ALL rows.
        Put aside, not used, when spec, driver text or store (RF_STORE) differ. A row that is run again after a break sits in another slot / batch: another draw from the first turned digit on, told in OUT.info.json refill.saved (rows taken over)
usage: refill162c.py --driver joint159|joint161|joint159m|joint164|joint164m|joint144|joint138 --spec S --out O [--stat-from N] [--no-graph]      OUT.info.json has 'refill': slot, first step, last step of every row, occupancy"""
import os,sys,json,time,inspect,hashlib,gzip,io
HERE=os.path.dirname(os.path.abspath(__file__));DRV=('joint159','joint161','joint159m','joint164','joint164m','joint144','joint138');TABS=DRV[:5];LOSS=('joint161','joint164','joint164m')
class RF: rows=[];order=[];MF=0;slot=0;at={};H={};lists=None;v2=None;cnt=[];g=None;used=set();log={};steps=0;occ=0;save=None;saved={};key=None
# ---------------------------------------------------------------- the driver's text
def text(d):
    """-> text, path"""
    assert d in DRV,d
    if d in TABS: import importlib;s,F=importlib.import_module(d).text()
    else: F=os.path.join(HERE,d+'.py');s=open(F).read()
    R=[("assert w==3 and not J.led","assert w==3 and r not in J.led"),("end=max(p+x['n_end'] for p,x in zip(plen,rows))+1","end=RF.end()+1"),
       ("r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'] and chunk169","r=RF.slot;assert list(ids)==rows[r]['prompt_ids'] and chunk169"),
       ("            if not J.led:\n                for r in range(N):\n","            new=[r for r in range(N) if r not in J.led and sl.items[r] is not None]\n            if new:\n                for r in new:\n"),
       (";M=[x['meta']['M'] for x in rows]\n",";M=[x['meta']['M'] for x in rows];RF.lists=dict(rows=rows,j=j,plen=plen,ex=ex,xs=xs,M=M)\n"),
       ("BN.EI.MF==len(rows)","BN.EI.MF==RF.MF"),("BN.install=lambda:(install(rows),xl_install(rows))","BN.install=lambda:(install(RF.first()),xl_install(RF.first()))") if d in LOSS else ("BN.install=lambda:install(rows)","BN.install=lambda:install(RF.first())")]
    if d in TABS: R+=[("            if not J.nst: start(eng,sl)\n","            if new: start(eng,sl,new)\n"),("        def start(s,sl):","        def start(s,sl,new):"),("            for r,L in J.led.items():\n                if L.j=='Tab' and plen[r] in L.tab:","            for r in new:\n                L=J.led[r]\n                if L.j=='Tab' and plen[r] in L.tab:")]
    if d=='joint138': R+=[("[r for r in range(N) if J.led[r].x and sl.items[r] is not None]","[r for r in range(N) if sl.items[r] is not None and J.led[r].x]")]
    for a,b in R: assert s.count(a)==1,(d,s.count(a),a);s=s.replace(a,b)
    assert 'c[0]+=1' not in s and s.count('range(N)')>0;rf_resume(s+''.join(open(os.path.join(HERE,m+'.py')).read() for m in('joint164','joint164m')[:1+(d=='joint164m')] if d in('joint164','joint164m')));return s,F      # their ledgers are not in the text: in the key of the kept rows
def plan(spec):
    """slots and order of a spec"""
    X=spec['rows'];RF.rows=X;RF.MF=min(len(X),int(os.environ.get('RF_MF') or spec.get('mf') or 50));assert len({x['rid'] for x in X})==len(X),'row names twice'
    L=[x['meta'].get('len0') for x in X];RF.order=sorted(range(len(X)),key=lambda i:-L[i]) if all(l is not None for l in L) else list(range(len(X)));os.environ['E93_MF']=str(RF.MF)      # sorted() keeps the order of equal ones
    for k in('slot','steps','occ'): setattr(RF,k,0)
    RF.at,RF.H,RF.used,RF.log,RF.cnt={},{},set(),{},[]
def rf_resume(s):
    """rows an earlier start of the same run has finished (RF_SAVE): out of the queue"""
    RF.save,RF.saved=os.environ.get('RF_SAVE') or None,{}
    if not RF.save or not RF.rows: return
    os.makedirs(RF.save,exist_ok=True);RF.key=hashlib.sha1((s+json.dumps(RF.rows,sort_keys=True)+os.environ.get('RF_STORE','')+str(RF.MF)+(sys.argv+['16'])[sys.argv.index('--stat-from')+1 if '--stat-from' in sys.argv else -1]).encode()).hexdigest();f=RF.save+'/KEY'
    if os.path.exists(f) and open(f).read()!=RF.key:      # not mixed, not removed
        n=f'{RF.save}/other_{int(time.time())}';os.makedirs(n);[os.replace(f'{RF.save}/{q}',f'{n}/{q}') for q in os.listdir(RF.save) if q=='KEY' or q[0]=='r'];print('[refill] the kept rows are of another spec, driver text, store, number of slots or record start: put aside, all rows run',flush=True)
    if not os.path.exists(f): open(f,'w').write(RF.key)
    RF.saved={i:q for i,q in((i,f'{RF.save}/r{i:04d}.gz') for i in range(len(RF.rows))) if os.path.exists(q)}
    if len(RF.saved)==len(RF.rows): i=RF.order[-1];del RF.saved[i]      # finish() wants a run: the last one again
    if RF.saved: RF.order=[i for i in RF.order if i not in RF.saved];RF.MF=min(RF.MF,len(RF.order));os.environ['E93_MF']=str(RF.MF);print(f'[refill] {len(RF.saved)} rows were finished by an earlier start; {len(RF.order)} rows to run in {RF.MF} slots',flush=True)
def rf_cpu(x):
    if torch.is_tensor(x): return x.detach().cpu().clone()
    return {k:rf_cpu(v) for k,v in x.items()} if isinstance(x,dict) else type(x)(rf_cpu(v) for v in x) if type(x) in(list,tuple) else x
def rf_dev(x,d):
    if torch.is_tensor(x): return x.to(d)
    return {k:rf_dev(v,d) for k,v in x.items()} if isinstance(x,dict) else type(x)(rf_dev(v,d) for v in x) if type(x) in(list,tuple) else x
def rf_keep(i,it):
    """row i is done: one file, whole or not there"""
    h={k:v for k,v in RF.H[i].items() if k!='led'};L=RF.H[i]['led'];b=io.BytesIO();torch.save(dict(h=rf_cpu(h),led=rf_cpu(vars(L)),gen=it['_gen'],st=it['st'],log=RF.log[i],MF=RF.MF),b);f=f'{RF.save}/r{i:04d}.gz';open(f+'.new','wb').write(gzip.compress(b.getvalue(),1));os.replace(f+'.new',f)
def rf_row(C,led):
    """class of a table row's ledger; joint164.both() holds two"""
    return C if inspect.isclass(C) else cells(C)['Unit' if led.get('unit') else 'Tab'].cell_contents
def rf_take(its,d,stops):
    g=RF.g
    for i,f in RF.saved.items():
        q=torch.load(io.BytesIO(gzip.decompress(open(f,'rb').read())),map_location='cpu',weights_only=False);C=rf_row(g['_c'][0],q['led']) if RF.rows[i]['meta']['j']=='Tab' else g['Row'];L=object.__new__(C);vars(L).update(q['led']);RF.H[i]=dict(rf_dev(q['h'],d),led=L);RF.log[i]=q['log'];its[i]=dict(x=RF.rows[i],_gen=q['gen'],st=q['st'],stops=stops,end=True)
def end(): return max(len(x['prompt_ids'])+x['n_end'] for x in RF.rows)
def first():
    """the rows of the first fill, for install(); the others get its checks here"""
    ex=lambda x:bool(x['meta'].get('x')) or x['meta']['j']=='LzJ'
    for x in RF.rows: assert x['meta']['j'] in RF.g['ARMS'] and x['sched']==[[1,['exact' if ex(x) else 'rsr']]]+[[RF.g['NEVER'],['rsr']]]*(x['meta']['j']=='LzJ') and x['kind']=='Q' and not x.get('klref') and not x.get('actions') and not any(x.get(k) for k in('arm','probe')) and x.get('record') is None,('not a row of these drivers',x['rid'])
    if 'XL' in RF.g: assert all(x['meta'].get('res')==RF.rows[0]['meta'].get('res') and x['meta'].get('gate')==1 for x in RF.rows),'one extra loss for all rows'
    assert not(any(x['meta'].get('x') for x in RF.rows) and any(x['meta']['j']=='LzJ' for x in RF.rows)),'FP32 and FP16 states in one run'
    return [RF.rows[i] for i in RF.order[:RF.MF]]
RF.end,RF.first=staticmethod(end),staticmethod(first)
# ---------------------------------------------------------------- one slot, two rows
def mods():
    """the modules that hold something a slot; None where the driver does not use them"""
    g=RF.g;V=g.get('V2');return g['J'],g['T'],g['C'],g['BN'],V,(V.W if V else None),(g['S158'].X if 'S158' in g else None)
def cells(f): return dict(zip(f.__code__.co_freevars,f.__closure__ or ()))
def counters(f):
    """the prompt counters 'c' (rows in the order of the prompts) of two139u.py's prefill inside the driver's"""
    o=[];S=[f];seen=set()
    while S:
        f=S.pop()
        if not inspect.isfunction(f) or id(f) in seen: continue
        seen.add(id(f));c=cells(f)
        if f.__name__=='prefill' and 'c' in c and os.path.basename(f.__code__.co_filename)=='two139u.py': o.append(c['c'].cell_contents)
        S+=[v.cell_contents for v in c.values() if inspect.isfunction(v.cell_contents)]
    return o
A2=('by','n2','nd','pw');KEYS=('codes','aux','qp','qps','qv','qvs')
def harvest(sl,r):
    """row at[r] has ended: what the slot holds of it -> H[row]"""
    J,T,C,BN,V,W,X=mods();i=RF.at.pop(r);S=BN.S;assert i not in RF.H and r in J.led;h=RF.H[i]={}
    if r in S.active: BN.retire(r,S.active[r])
    for n,D in dict(done=S.done,writes=S.writes,kind=S.kind,led=J.led,nc=getattr(J,'nc',{}),last=J.last,err=T.err,**(dict(sw=W.sw,total=W.total) if V else {})).items():
        if r in D: h[n]=D.pop(r)
    h['CS']=torch.stack([C.CS[q][1][r] for q in sorted(C.CS)]);h.update({n:getattr(J,n)[r].copy() for n in A2});h['ks']=J.ks[r].clone();h['ex']=J.ex[r]
    if hasattr(J,'pl'): h['pl']=J.pl[r].clone()
    if V: h.update(lz=V.U.lz[r],cs=torch.stack([W.cs[q][r] for q in sorted(W.cs)]),wst=torch.stack([w[r] for w in W.st]),cnt=W.cnt[r].clone());V.U.pend.pop(r,None);W.pend.pop(r,None)
    if X:
        if hasattr(X,'M'): h.update(arr=X.arr[:,r].copy(),aerr=X.err[:,r].copy(),mcs=[torch.stack([m.cs[q][r] for q in sorted(m.cs)]) for m in X.M])
        else: h.update(ct=X.ct[r].copy(),xerr=X.err[r].copy())
        if X.crc is not None: h['crc']=X.crc[r].copy()
    if 'XL' in RF.g: Y=RF.g['XL'];h.update(off=int(Y.off[r]),want=Y.want[:,r].copy(),acc=Y.acc[:,:,r].clone(),smp=[(i,*v[1:]) for v in Y.smp if v[0]==r]);Y.smp=[v for v in Y.smp if v[0]!=r]
def renew(sl,r,x):
    """slot r as it was before the first row, then the lists of the new one"""
    J,T,C,BN,V,W,X=mods();assert r not in J.led and r not in BN.S.active and sl.items[r] is None
    for q in C.CS: C.CS[q][1][r]=0
    BN.S.st[:,r]=0
    for n in A2: getattr(J,n)[r]=0
    J.ks[r]=0;J.a2[r]=0;J.dr[r]=0
    if hasattr(J,'pl'): J.pl[r]=0
    for a in J.ov.values(): a[0][r]=0;a[1][r]=0
    for D in(J.sh,J.gone):
        for k in [k for k in D if k[0]==r]: del D[k]
    for d in sl.state['S'].values():
        for n in KEYS+('f32',): d[n][r]=0
    if V:
        for q,d in W.d.items():
            for n in KEYS: d[n][r]=0
            d['mode'][r]=-1;W.cs[q][r]=0
        for w in W.st: w[r]=0
        W.cnt[r]=0
    if X:
        if hasattr(X,'M'):
            for h in X.at: h[r]=0
            X.arr[:,r]=-1;X.arr[0,r]=0;X.err[:,r]=np.nan
            for m in X.M:
                for q,d in m.d.items():
                    for n in KEYS: d[n][r]=0
                    d['mode'][r]=-1;m.cs[q][r]=0
                for w in m.st: w[r]=0
        else:
            for h in X.hb: h[r]=False
            X.ct[r]=-1;X.err[r]=np.nan
        if X.crc is not None: X.crc[r]=0
    if 'XL' in RF.g: Y=RF.g['XL'];Y.on[r]=True;Y.off[r]=-1;Y.want[:,r]=0;Y.m[r]=1.;Y.acc[:,:,r]=0
    m=x['meta'];e=bool(m.get('x'));L=RF.lists;L['rows'][r]=x;L['j'][r]=m['j'];L['plen'][r]=len(x['prompt_ids']);L['ex'][r]=e;L['xs'][r]=e or m['j']=='LzJ';L['M'][r]=m['M'];assert J.rows is L['rows'] and J.ex is L['ex'] and T.ex is L['xs']
    if V: V.U.lz[r]=m['j'] in RF.g['JT'];RF.v2[r]=dict(x,meta=dict(m,j='LzU' if V.U.lz[r] else 'LzO'))
def restore():
    """slots -> rows of the spec, in every place finish() and br190.main's last lines read"""
    J,T,C,BN,V,W,X=mods();n=len(RF.rows);H=[RF.H[i] for i in range(n)];S=BN.S;assert not S.active and not S.done and not J.led;s=lambda k:torch.stack([h[k] for h in H],1)
    for k,D in dict(done=S.done,writes=S.writes,kind=S.kind,led=J.led,nc=getattr(J,'nc',{}),last=J.last,err=T.err,**(dict(sw=W.sw,total=W.total) if V else {})).items():
        D.clear();D.update({i:h[k] for i,h in enumerate(H) if k in h})
    Q=s('CS')
    for z,q in enumerate(sorted(C.CS)): C.CS[q]=(C.CS[q][0],Q[z])
    for k in A2: setattr(J,k,np.stack([h[k] for h in H]))
    J.ks=torch.stack([h['ks'] for h in H]);J.ex=[h['ex'] for h in H];J.rows=RF.rows
    if 'pl' in H[0]: J.pl=torch.stack([h['pl'] for h in H])
    if V:
        Q=s('cs')
        for z,q in enumerate(sorted(W.cs)): W.cs[q]=Q[z]
        W.st=list(s('wst'));W.cnt=torch.stack([h['cnt'] for h in H]);V.U.lz=[h['lz'] for h in H]
    if X:
        if hasattr(X,'M'):
            X.arr=np.stack([h['arr'] for h in H],1);X.err=np.stack([h['aerr'] for h in H],1)
            for k,m in enumerate(X.M):
                Q=torch.stack([h['mcs'][k] for h in H],1)
                for z,q in enumerate(sorted(m.cs)): m.cs[q]=Q[z]
        else: X.ct=np.stack([h['ct'] for h in H]);X.err=np.stack([h['xerr'] for h in H])
        X.crc=np.stack([h['crc'] for h in H]) if 'crc' in H[0] else None
    if 'XL' in RF.g: Y=RF.g['XL'];Y.off=np.array([h['off'] for h in H]);Y.want=np.stack([h['want'] for h in H],1);Y.acc=torch.stack([h['acc'] for h in H],2);Y.smp=sorted((v for h in H for v in h['smp']),key=lambda v:(v[1],v[0]))
# ---------------------------------------------------------------- br185.main with a queue
def serve(eng,sl,smp,TE,IM,EOS,stat):
    """prompts, steps, sampling, ends = br185.main (rows of kind Q, no hook, no klref); -> items in the order of the spec"""
    BR=RF.g['BR'];X,MF=RF.rows,RF.MF;its=[None]*len(X);wait=list(RF.order);RF.cnt=counters(eng.prefill);assert len(RF.cnt)==(RF.g.get('V2') is not None),'the prompt counter of two139u.py'
    def admit(r):
        i=wait.pop(0);x=X[i];RF.slot=r
        if r in RF.used: renew(sl,r,x)
        RF.used.add(r);RF.at[r]=i
        for c in RF.cnt: c[0]=r
        it=dict(x=x,ids=list(x['prompt_ids']),cap=x['n_end'],gen=torch.Generator().manual_seed(int(x['seed'])),ent=[],marg=[],lp=[],stops=(IM,EOS),st=[],fired=set());c1,lg=eng.prefill(it['ids']);sl.join(r,c1,len(it['ids']));del c1
        for d in sl.state['S'].values(): d['mode'][r]=1
        it['_gen']=[];sl.items[r]=it;sl.set_meta(r);tk=smp(lg.view(1,-1),[(it,0)])[0]
        if x['hist'] and len(x['hist'])>0 and (x['t_b']>0 or x['after']=='forced'): tk=int(x['hist'][0])
        it['_gen'].append(tk);it['next']=tk;its[i]=it;it['sched']=sorted([(int(t),list(ac)) for t,ac in x.get('sched',[])],key=lambda z:z[0]);RF.log[i]=[r,RF.steps,None]
        assert it['cap']>1 and (tk not in it['stops'] or BR.forced_at(it,0)),('ended by its first token',x['rid'])      # the old drivers stop here too (no ledger yet)
    def fin(r):
        RF.log[RF.at[r]][2]=RF.steps;it=sl.items[r];sl.items[r]=None;sl.lens[r]=0;sl.done.pop(r,None);sl.set_meta(r);it['end']=True;i=RF.at[r];harvest(sl,r);RF.save and rf_keep(i,it)
    rf_take(its,eng.dev,(IM,EOS));t0=time.time()
    for r in range(MF): admit(r)
    print(f'[br185] admitted {MF} rows {time.time()-t0:.0f}s; waiting {len(wait)}',flush=True);tl0=last=time.time();s0=0;tp=0.
    while any(it is not None for it in sl.items):
        todo=[]
        for r,it in enumerate(sl.items):
            if it is None: continue
            for i,(t,ac) in enumerate(it['sched']):
                if t==len(it['_gen']) and i not in it['fired']: it['fired'].add(i);todo.append((r,ac))
        if todo: BR.apply185(eng,sl,todo,None,None)
        live=[r for r in range(MF) if sl.items[r] is not None];toks=torch.full((MF,),eng.pad_id,dtype=torch.long);toks[live]=torch.tensor([sl.items[r]['next'] for r in live],dtype=torch.long)
        if RF.steps==int(os.environ.get('RF_STOP') or -1): raise SystemExit('stopped by RF_STOP (test of the kept rows)')
        lg=eng.step(sl,toks,MF);RF.steps+=1;RF.occ+=len(live);lsm=torch.log_softmax(lg.float().reshape(MF,-1),-1);ent=-(lsm.exp()*lsm).sum(-1)
        tk=smp(lg.reshape(MF,-1),[(sl.items[r],len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(MF)]);ch=torch.zeros(MF,dtype=torch.long)
        for r in live:
            it=sl.items[r];n=len(it['_gen'])
            if BR.forced_at(it,n): tk[r]=int(it['x']['hist'][n])
            ch[r]=tk[r]
        S=torch.stack([lsm.gather(1,ch.to(eng.dev)[:,None])[:,0],lsm[:,TE],lsm[:,IM],ent,torch.zeros_like(ent)],1).cpu().tolist()
        for r in live:
            it=sl.items[r];n=len(it['_gen'])
            if n>=it['x']['t_b']-stat: it['st'].append([round(v,4) for v in S[r]])
            it['_gen'].append(tk[r]);it['next']=tk[r]
            if len(it['_gen'])>=it['cap'] or (tk[r] in it['stops'] and not BR.forced_at(it,len(it['_gen'])-1)): fin(r)
        if wait:
            new=[r for r in range(MF) if sl.items[r] is None][:len(wait)];t=time.time()
            for r in new: admit(r)
            if new: tp+=time.time()-t;print(f'[refill] step {RF.steps}: slots {new} to rows {[RF.at[r] for r in new]}, waiting {len(wait)}',flush=True)
        now=time.time()
        if now-last>60: print(f'[br185] {now-t0:.0f}s steps {RF.steps} live {len(live)} {RF.steps/(now-tl0):.2f} steps/s, last minute {(RF.steps-s0)/(now-last):.2f}, waiting {len(wait)}',flush=True);last=now;s0=RF.steps
    if RF.g.get('V2'): RF.g['V2'].U.pend.clear()
    restore();RF.tp=tp;return its
def main185():
    """br185.main around serve()"""
    import argparse;BR=RF.g['BR'];p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--out',required=True);p.add_argument('--no-graph',action='store_true');p.add_argument('--stat-from',type=int,default=16);a=p.parse_args();spec=json.load(open(a.spec));rows=spec['rows'];assert rows==RF.rows
    if spec.get('plan'): assert os.path.basename(os.environ['E168_PLAN'])==spec['plan']+'.pt',('spec plan',spec['plan'],os.environ['E168_PLAN'])
    MF=BR.EF.MF;assert MF==RF.MF;model,tok,rt,wck=BR.lib97.load();att=BR.H.Engine(model).att;label,kv_pick,state,entry=BR.G98.resolve('K3P');eng,ctx=BR.EI.build(model,tok,att,label,kv_pick,state,graph=not a.no_graph);TE=tok.convert_tokens_to_ids('</think>');smp=BR.ET.Sampler('prod');Tmax=((end()+16+1023)//1024)*1024
    per=BR.EU.bytes_row(eng,Tmax,state);free=torch.cuda.mem_get_info()[0];print(f'[br185] rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per/2**20:.0f} MiB free {free/2**30:.1f} GiB need {MF*per/2**30:.1f} GiB hook False',flush=True)
    if hasattr(eng.state_store,'slices'): eng.state_store.slices=[]
    t0=time.time()
    with torch.no_grad(),rt.context(),ctx():
        sl=eng.slice_cls(eng,Tmax)
        for d in sl.state['S'].values(): d['mode']=d['mode'].clone()
        its=serve(eng,sl,smp,TE,BR.M.IM_END,tok.eos_token_id,a.stat_from)
    wall=time.time()-t0
    with open(a.out,'w') as f:
        for x,it in zip(rows,its): g=it['_gen'];f.write(json.dumps(dict(rid=x['rid'],group=x['group'],t_b=x['t_b'],after=x['after'],kind=x['kind'],actions=x.get('actions',[]),sched=x.get('sched',[]),arm=x.get('arm'),probe=x.get('probe',0),prompt_ids=x['prompt_ids'],seed=x['seed'],n_end=x['n_end'],gen=g,stat_from=max(0,x['t_b']-a.stat_from),st=it['st'],stopped=bool(g) and g[-1] in it['stops'] and not BR.forced_at(it,len(g)-1),arm_stats=None,meta=x.get('meta',{})))+'\n')
    n=sum(len(it['_gen']) for i,it in enumerate(its) if i not in RF.saved);info=dict(wall=wall,steps=RF.steps,rows=len(rows),MF=MF,Tmax=Tmax,gpu=torch.cuda.get_device_name(),peak_gib=torch.cuda.max_memory_allocated()/2**30,ls=BR.ls126.STATS,plan=os.environ['E168_PLAN'],graph=eng.graph_info if hasattr(eng,'graph_info') else None,hook=False,refill=dict(driver=RF.driver,saved=sorted(RF.saved),store=os.environ.get('RF_STORE','bf16'),occupancy=RF.occ/max(RF.steps*MF,1),tokens=n,refill_s=RF.tp,rows=[RF.log[i] for i in range(len(rows))]))
    json.dump(info,open(a.out+'.info.json','w'),default=str);print(f'[refill] {len(rows)} rows in {MF} slots: {RF.steps} steps, occupancy {RF.occ/max(RF.steps*MF,1):.3f}, {n} tokens, {n/max(wall,1e-9):.0f} tokens/s; prompts of refills {RF.tp:.0f} s',flush=True);print('[br185] done',json.dumps({k:v for k,v in info.items() if k!='refill'},default=str),flush=True)
def setup(g):
    """g: names of the loaded driver"""
    global torch,np;import torch,numpy as np;RF.g=g;g['BR'].main=main185;V=g.get('V2')
    if V:
        i0=V.install0
        def install0(rows): RF.v2=rows;return i0(rows)
        V.install0=install0
if __name__=='__main__':
    _i=sys.argv.index('--driver');RF.driver=sys.argv[_i+1];del sys.argv[_i:_i+2];plan(json.load(open(sys.argv[sys.argv.index('--spec')+1])));print(f'[refill] {RF.driver}: {len(RF.rows)} rows, {RF.MF} slots, order '+('longest original first' if RF.order!=list(range(len(RF.rows))) else 'of the spec'),flush=True)
    _t,__file__=text(RF.driver);__name__='refill162_driver';exec(compile(_t,f'refill162c({RF.driver}.py)','exec'),globals());setup(globals());main()
