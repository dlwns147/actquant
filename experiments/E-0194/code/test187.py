"""test187.py [all] | dry SPEC.. (T187_PACK=1: text for the packed KV store) (container, CPU): arm Y = joint187.py + refill187.py against arm Q = joint179w.py. test179w.py's harness (read at run time, not edited): real driver text, refill loop, ledger, all six state stores, conversions, checks; stub model and layer steps, so both arms see one token history
  loop   test179w.py's part 3 (12 rows, every head through random served widths, one row that ends by full memory): Y with 3 slots = 12 slots = killed and started again; bytes and widths = verify179.walk; and = arm Q's own run in tokens, bytes, KV widths, the token at which every head arrives in every store and every KV unit goes down
         named after the run: constants held by each store = U8u, U6u, U4u, U3u, U2u _cmp.npz, kap, tau too; a = 0; x = 0 in every store; prompt scale 1
  kern   the writes by the SOURCES of the kernels run program by program, layers 0, 11, 23, 3 rows, 7 writes, Y's own step (xl_layer + state179.step159); before writes 2 to 5 heads go down (8 > 6 > 4 > 3 > 2, some skip widths), at most one step a write. EVERY head-write is held against one plain write of the same stored bytes with the constants read from U{w}u_cmp.npz, w = the head's width by the test's own list: codes, scales, queue bit for bit.
         control: the first write after a change, with the constants of the width before, and with V178cw{w} (Q): how many heads would store other codes
NOT covered: compiled kernels, captured graph, real prompt pass, memory, the fused write: smokes s179y, s179ky"""
import os,sys,json,subprocess,types
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F3=os.path.join(HERE,'test179w.py');_t=open(F3).read();W7=os.environ.get('T187_DIR','/tmp/test187');os.environ['T179_DIR']=W7
def _p(a,b):
    global _t
    assert _t.count(a)==1,('test179w.py has changed',_t.count(a),a);_t=_t.replace(a,b)
_p("import refill179w as M;d=S['driver'];","d=S['driver'];M=__import__('refill187' if d=='joint187' else 'refill179w');");_p("t,F=M.text(d);g=vars(M)","t,F=M.text(d);t=pack(t);g=vars(M)");_p("if d!='joint179w': return M,g","if d not in('joint179w','joint187'): return M,g");_p("    assert not ENC[1],","    S['driver']=='joint187' and named(g)\n    assert not ENC[1],")
def pack(t):
    if os.environ.get('T187_PACK'): import pkv179k;t=pkv179k.adapt(t)
    return t
_a,_b=__name__,__file__;__name__='test179w_part';__file__=F3;exec(compile(_t,F3,'exec'),globals());__name__,__file__=_a,_b;W=W7
WS=(6,4,3,2)
def cfile(C,n): Z=np.load(C.coef_path(n));return np.stack([Z[x] for x in('ah','bh','ch')],-1).astype(np.float32),float(Z['kap']),float(Z['tau'])
def named(g):
    C,XL,X=g['C'],g['XL'],g['S158'].X;c,k,t=cfile(C,'U8u');assert C.NAME=='U8z' and np.array_equal(C.CO,c) and (C.KAP,C.TAU)==(k,t) and (np.asarray(C.Z['ph'])==1).all() and not c[...,0].any() and X.wid==list(WS)
    for m,w,x in zip(X.M,WS,X.xl): c,k,t=cfile(C,f'U{w}u');assert m.wid==w and all(np.array_equal(np.asarray(m.co[j].cpu()),c[j]) for j in range(24)) and (m.kap,m.tau)==(k,t) and not c[...,0].any() and not x.any(),w
    assert not XL.X.any() and {k for k,_ in XL.F}>={0,2,3,4,5} and all(not f.any() for f in XL.F.values());print(f'[test187] constants held: 8 bit = U8u, then {[f"U{w}u" for w in WS]}, kap {C.KAP} {[m.kap for m in X.M]}, a = 0 everywhere, prompt scale 1; added loss 0 in all {XL.X.shape[1]*XL.X.shape[2]} heads and in {len(XL.F)} factor tables PASS',flush=True)
def spec(S): S=json.loads(json.dumps(S));S.update(driver='joint187',cmp='U8z',mid=[[f'V178w{w}',f'U{w}z'] for w in WS]);[x['meta'].update(res='NONE') for x in S['rows']];return S
LY,ST=(0,11,23),7;KEYS=('codes','aux','qp','qps','qv','qvs')
def plan(h,s):
    """width head h (0 .. 31) goes to before write s (0 ..), None: stays. Row 0 only: rows 1, 2 keep 8 bit / go down one write later"""
    P={0:{1:6,2:4,3:3,4:2},1:{1:4,3:2},2:{2:6,4:3},3:{1:2},4:{3:3},5:{2:4},6:{1:6}};return P.get(h%8,{}).get(s)
def kern():
    import torch;torch.set_grad_enabled(False);cp=torch.device('cpu');S=json.load(open('/SSD/actquant_rloop/E-0191/specs/s179y.json'));f=W+'/k.spec.json';json.dump(S,open(f,'w'));env(S);sys.argv=['refill187.py','--spec',f,'--out',W+'/k','--no-graph'];M,g=load(S);import trishim190 as TR,test190s1 as TS,fitref168;f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];T=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:T(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;md=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k','kern158'));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163
    C,BN,d170,XL,S9,V2=(g[k] for k in('C','BN','d170','XL','S158','V2'));Gd=__import__('gdn126');SW=V2.SW;m=3;C.K9=SW.K9=md.cmp191k;BN.G9=SW.G9=md.gdn190r;S9.K=S9.S8.K=md.kern158;md.gdn126s._sts,md.cmp191k._m0,md.cmp191k._comp,md.gdn190r._rsr=(getattr(md.kern158,n) for n in('_sts','_m0','_comp','_rsr'))
    form=lambda f:{q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(f,map_location='cpu',weights_only=False)['plan'].items()};pl=form(PT['U8']);p2=form(PT['A2']);lay={q:Gd.Lay(*pl[q],cp) for q in range(24)};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);st={}
    for q in range(24): src=TS.make_layer([8]*32,m,cp,100+q)[1] if q in LY else st[0];st[q]=dict({n:src[n].clone() for n in KEYS},f32=z(m,32,128,128) if q in LY else None,mode=torch.full((m,),2,dtype=torch.int32))
    d170.TT=d170.SB=torch.arange(m,dtype=torch.int32)*7+37;UT=TS.tables(None,24,32);BN.S.ut=[UT[:,q].contiguous() for q in range(24)];BN.S.st=z(24,m,32,3);BN.S.writes={r:0 for r in range(m)};C.CS.clear();C.BUF.clear();per=md.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max'])
    sl=types.SimpleNamespace(state={'S':st},items=[dict(_gen=[],x=dict(rid=r)) for r in range(m)],lens=torch.zeros(m,dtype=torch.long));c2,ka,ta=cfile(C,'A2');ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32));SW.LIM={};SW.COPY=False;SW.alloc(ss,m,pl,p2,C.CO,c2,(C.KAP,C.TAU),(ka,ta));S9.W.sw={};S9.menu(S);S9.build_mid(ss,m,S['mid']);S9.alloc(ss,m);S9.X.eng=eng=types.SimpleNamespace(state_store=ss)
    XL.X=np.zeros((m,24,32),np.float32);XL.on=np.ones(m,bool);XL.m=torch.ones(m);XL.lay=lay;XL.acc=z(6,24,m,32);K0={8:cfile(C,'U8u'),**{w:cfile(C,f'U{w}u') for w in WS}};KQ={8:cfile(C,'U8a'),**{w:cfile(C,f'V178cw{w}') for w in WS}};cur=np.full((m,24,32),8);low=np.array([S9.W.L[q].bits for q in range(24)]);raw=lambda t:t.contiguous().view(torch.uint8);n={};bad=0;chg=[0,0,0]
    def one(P,q,w,co,b4,inp,gate):
        """one plain write of the store of width w from the stored bytes b4 with constants co -> codes, scales, queue, read value"""
        L=P[0][q];c,k,t=co;d={**{x:b4[x].clone() for x in KEYS},'mode':gate.clone()};X=types.SimpleNamespace(L={q:L},d={q:d},co={q:torch.tensor(c[q]).contiguous()},cs={q:z(m,32,5)},st={q:z(m,32,3)},kap=k,tau=t);O=torch.zeros(m*32,128,dtype=torch.bfloat16);S9.launch(X,gate.clone(),md.gdn126s,q,*inp,O,z(m,32,128,128),True,m,32,16,128,128,8,4,{},per);return d,O,L
    def part(L,d,r,h): _,c,a,nb,na=L.heads[h];return [d['codes'][r,c:c+nb],raw(d['aux'][r,a:a+na]),*(raw(d[x][r,:,h]) for x in KEYS[2:])]
    eq=lambda a,b:all(torch.equal(x,y) for x,y in zip(a,b))
    for s in range(ST):
        was=cur.copy()
        for r,lag in((0,0),(2,1)):      # row 1 stays at 8 bit
            mv={}
            for q in LY:
                for h in range(32):
                    w=plan(h,s-lag)
                    if w and (S9.X.use[WS.index(w)][q,h]) and w<cur[r,q,h]: mv.setdefault(w,[]).append(q*32+h);cur[r,q,h]=w
            for w,hs in mv.items(): S9.convert(eng,sl,r,(hs,w),1000+s)
        P=S9.stores(st)
        for q in LY:
            inp=TS.inputs(m,32,16,cp,1000*q+s);G_=[x.clone() for x in S9.gates(q,st[q])];b4=[{x:e[q][x].clone() for x in KEYS} for _,e in P];O=torch.zeros(m*32,128,dtype=torch.bfloat16);SS=z(m,32,128,128);g['xl_layer'](q,lay[q],st[q]);assert all(torch.equal(raw(e[q][x]),raw(b[x])) for (_,e),b in zip(P,b4) for x in('codes','aux')),'the loss code changed a store'
            S9.step159(md.gdn126s,None,q,*inp,O,lay[q],st[q],SS,True,m,32,16,128,128,8,4,{},per)
            for k,w in((0,8),(2,6),(3,4),(4,3),(5,2)):
                I=[(r,h) for r in range(m) for h in range(32) if cur[r,q,h]==w];assert all(int(S9.X.at[q][r,h])==k for r,h in I)
                if not I: continue
                d,o,L=one(P[k],q,w,K0[w],b4[k],inp,G_[k])
                for r,h in I: ok=eq(part(L,d,r,h),part(L,P[k][1][q],r,h)) and torch.equal(raw(o.view(m,32,128)[r,h]),raw(O.view(m,32,128)[r,h]));bad+=not ok;n[w]=n.get(w,0)+1
                new=[(r,h) for r,h in I if was[r,q,h]!=w];dq=one(P[k],q,w,KQ[w],b4[k],inp,G_[k])[0] if new else None
                for v in sorted({int(was[r,q,h]) for r,h in new}):
                    dv=one(P[k],q,w,K0[v],b4[k],inp,G_[k])[0]
                    for r,h in new:
                        if was[r,q,h]==v: a=part(L,P[k][1][q],r,h);chg[0]+=1;chg[1]+=not torch.equal(part(L,dv,r,h)[0],a[0]);chg[2]+=not torch.equal(part(L,dq,r,h)[0],a[0])
        d170.TT.add_(1);print('[test187 kern] write',s+1,'head-writes by width',n,'differ',bad,flush=True)
    ok=not bad and set(n)=={8,*WS} and chg[0]>50 and chg[1]>.9*chg[0];print(f"[test187] kernels: {sum(n.values())} head-writes of Y's own step, by width {n}, against a plain write with U{{width}}u read from its file: {bad} differ in codes, scales, queue or read value; {chg[0]} first writes after a width change: with the constants of the width before {chg[1]} of them would store other codes, with Q's constants of the same width {chg[2]}:",'PASS' if ok else 'FAIL',flush=True);sys.exit(not ok)
def all187():
    import shutil,time;H=__import__('hashlib').sha256(b''.join(open(HERE+'/'+f,'rb').read() for f in('joint187.py','refill187.py','test187.py'))).hexdigest();fail=0
    if not(os.path.exists(W+'/src') and open(W+'/src').read()==H): shutil.rmtree(W,ignore_errors=True);os.makedirs(W);open(W+'/src','w').write(H)
    B=build();[json.dump(s,open(f'{W}/{k}.json','w')) for k,s in(('d',B['d']),('y',spec(B['d'])),('z',spec(B['e'])))];V=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');V.pop('RF_SAVE',None);J=[];R=[]
    def go(k,a,done,want=0,**e): os.path.exists(done) or J.append((k,a,done,want,e))
    r=lambda k,s,o,d,*w,**e:go(k,['one',o,f'{W}/{s}.json',f'{W}/{o}.jsonl'],f'{W}/{o}.jsonl.{d}.json',*w,**e)
    go('kern',['kern'],W+'/kern.ok');r('d','d','d','hc');r('y','y','y','hc');r('yb','z','yb','hc');r('yc0','y','yc','hc0',9,CPU162_KILL='900',RF_SAVE=W+'/keep');r('yc1','y','yc','hc',RF_SAVE=W+'/keep')
    while J or R:
        for j in list(J):
            if len(R)<4 and not(j[0]=='yc1' and not os.path.exists(f'{W}/yc.jsonl.hc0.json')): J.remove(j);R.append((subprocess.Popen([sys.executable,'-u',os.path.join(HERE,'test187.py'),*j[1]],stdout=open(f'{W}/{j[0]}.log','w'),stderr=subprocess.STDOUT,env=dict(V,**j[4])),j))
        for q,j in list(R):
            if q.poll() is not None:
                R.remove((q,j));j[0]=='kern' and not q.returncode and open(j[2],'w').write('1')
                if q.returncode!=j[3]: fail+=1;J[:]=[x for x in J if not(j[0]=='yc0' and x[0]=='yc1')];print('[test187] FAIL',j[0],'\n'+'\n'.join(l[:900] for l in open(f'{W}/{j[0]}.log').read().splitlines()[-14:]),flush=True)
        time.sleep(1)
    if fail: print('[test187] FAIL');sys.exit(1)
    J_=lambda k:json.load(open(f'{W}/{k}.jsonl.hc.json'));N=lambda k,n:np.load(f'{W}/{k}.jsonl.{n}.npz');rd=lambda k:[json.loads(l) for l in open(f'{W}/{k}.jsonl')]
    for k in('yb','yc'): bad,n,nz,*_=cmp(f'{W}/y.json',f'{W}/y.jsonl',f'{W}/{k}.jsonl');bad+=[] if J_('y')==J_(k) else ['head codes'];fail+=bool(bad);print(f"[test187] Y: 3 slots = {dict(yb='12 slots',yc='killed and started again')[k]}, {n} states and caches, {nz} record arrays:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    t=0;q,z=N('y','j107'),N('y','w179')
    for i,x in enumerate(json.load(open(W+'/y.json'))['rows']):
        p=len(x['prompt_ids']);w=walkm(x);la=int(q['last'][i])
        for n in range(p+1,la+1): t+=1;assert q['ledger'][i,n]==w[n][0]<=x['meta']['M'] and q['pw'][i,n,:3].tolist()==w[n][2],(i,n)
    p=N('d','j107');a,b=N('d','s159'),N('y','s159');u,v=N('d','u164'),N('y','u164');bad=[n for n in p.files if n in('ledger','pw','last','n2','M','maxb','first','plen','sw','state') and not np.array_equal(p[n],q[n],equal_nan=True)]+[k for k in('arr','ct','bits','wid','use') if not np.array_equal(a[k],b[k])]+['unit']*(not np.array_equal(u['at'],v['at']))+['full']*(not np.array_equal(N('d','w179')['full'],z['full']))+[(x['rid'],'text') for x,y in zip(rd('d'),rd('y')) if x['gen']!=y['gen'] or x['st']!=y['st']];fail+=bool(bad)
    print(f"[test187] Y against arm Q's own run, one token history: tokens, bytes, KV widths at {t} row-tokens (= verify179.walk too), token of {int((b['arr'][2:]>=0).sum())} arrivals of heads at {b['wid'].tolist()} bit and of {int((v['at']>=0).sum())} KV-unit lowerings:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    for k in('y','kern'): [print(l[:600]) for l in open(f'{W}/{k}.log').read().splitlines() if l.startswith(('[j187]','[test187]','[j149] head-writes','[j149] writes')) or 'CHECKS' in l]
    print('[test187]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1:] or ['all']
    if m[0]=='one': onew(*m[1:4])
    elif m[0]=='kern': kern()
    elif m[0]=='dry1': dry9(m[1])
    elif m[0]=='dry': [subprocess.run([sys.executable,'-u',__file__,'dry1',f],check=True) for f in m[1:]]
    else: all187()
