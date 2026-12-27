"""cpu162c.py (container, CPU): tests of refill162c.py = cpu162b.py + joint164, joint164m (tables of KV units, of units and blocks in one batch, by way of 3 bit, at the prompt's end, in an end-rule row) + joint164+p (packed store with a width a unit, pkv164.py through joint164p.py: rows of units alone, that store takes no single blocks). As cpu162b.py: cpu162.py + joint161, joint159m, two end-rule rows in every spec (hist, t_b), a run that is killed and taken up again, the packed store
  text       the three driver texts take every change of refill162.text() and compile
  all [D..]  for D in joint159 joint161 joint159m joint144 joint138: a small spec of 11 rows of all kinds of D with other prompts, limits, caps and ends, run (a) by the UNCHANGED driver and the UNCHANGED br185.main with 11 slots, (b) by refill162.py with 3 slots, (c) by refill162.py with 11 slots (d) as (b) with 'len0' in the rows (other order, other slots) (e) as (b), stopped by an error in the middle and started again on the rows kept (f) as (b) through joint163.py --base refill162b.py: packed KV store, its kernel built for the host (not joint138: its kinds have no packed path); then
             per row, a = b = c = d = e = f: tokens, step records, end, ledger / widths / 2-bit blocks / dropped at every token, last token, tokens of the conversion (row and single heads), their errors, writes per head counted in the "kernels", crc of the state codes and of all KV blocks after every block; J115_CHK=1 in all of them
  one D SPEC OUT old|new     one run
  dry SPEC   a spec up to the first call of the engine
Stubs: model, prompts, layer steps, the attention kernels (their torch twins of the driver); what a stub returns depends on the ROW (its name), never on the slot. Real: br185.main or refill162.serve, sampling, ledgers, install, both KV arenas and all lowerings, both state stores, prompt codes and join of both plans, conversions, modes, retire, checks, finish
NOT covered: the captured graph, Triton kernels, the engine's own join and prompt pass, prompt scale (J.pl), memory: smoke s162* on a GPU"""
import os,sys,json,types,zlib,subprocess,random,shutil,glob
A='/SSD/actquant_rloop';HERE=os.path.dirname(os.path.abspath(__file__));W0=os.environ.get('CPU162_DIR','/tmp/cpu162c');TABS=('joint159','joint161','joint159m','joint164','joint164m');PT=dict(U8=A+'/E-0194/U8.pt',A2=A+'/E-0194/A2.pt',HX1017=A+'/E-0183/plans/HX1017.pt');UB,PB,WIN,B4,B3,B2=14598240,6997856,8388608,1114112,851968,598016;blk=lambda n:max(0,(n-128)//128)
U164=('joint164','joint164m');LOSS=('joint161',)+U164;ev=lambda u,w:['KV'[u//32],u%32//4,u%4,w]
def units(d,R,h,a,px):
    """rows 1, 3, 6 (8) lower KV units; 8 stays a table of blocks where the store takes it"""
    al=lambda w,s:random.Random(s).sample([ev(u,w) for u in range(64)],64);A3=al(3,1);A2=al(2,2);rest=lambda x:[y for y in a if y not in x];q=a[:40]
    T={3:[[300,dict(s=[a[:5],a[40:60]],l=[ev(7,3),ev(33,2)])],[512,dict(l=[v for v in al(3,3) if v[:3]!=ev(7,3)[:3] and v[:3]!=ev(33,2)[:3]])],[640,dict(s=[a[100:500]],l=al(2,4)[:9])],[768,dict(s=[rest(set(a[:5]+a[40:60]+a[100:500]))])]],
       6:[[256,dict(l=A3,via3=1)],[512,dict(l=A2[:10])],[896,dict(s=[a[:20]],l=A2[10:50])],[1152,dict(s=[a[20:700]],l=A2[50:])]],1:[[217,dict(l=[ev(2,3),ev(63,2),ev(62,2)],s=[q[::2]])],[384,dict(l=[ev(2,2)]+[ev(u,2) for u in range(8,24)])],[768,dict(s=[rest(q[::2])[:300]],l=[ev(u,3) for u in range(40,60)])],[1024,dict(l=[ev(u,2) for u in range(40,50)])]]}
    for t in T.values():      # a unit goes down only
        w={}
        for _,e in t:
            if 'l' in e: e['l']=[v for v in e['l'] if w.get(tuple(v[:3]),4)>v[3]];w.update({tuple(v[:3]):v[3] for v in e['l']})
    if px: T[8]=[[384,dict(l=al(3,5))],[640,dict(l=al(2,6)[:33],s=[a[::7]])]]
    if d=='joint164m':
        u=json.load(open(os.path.join(HERE,'use164m.json')));w2=json.load(open(os.path.join(HERE,'wid161.json')))['A2'];h['mid']=[['U6','U6a'],['U4','U4a']];six,four=([x for x in a if u[k][x] and w2[x]<int(k)] for k in '64');at={}
        def m(T):
            """moves a head may make: down, once a token, never after its last width"""
            at={x:8 for x in a}
            for n,e in T:
                seen=set()
                def ok(x,w): v=at[x]>(w or 0) and x not in seen and (w is None or w2[x]<w and bool(u[str(w)][x]));v and (seen.add(x),at.__setitem__(x,w or 0));return v
                if 'm' in e: e['m']=[[w,g] for w,g in([w,[x for x in g if ok(x,w)]] for w,g in e['m']) if g]
                if 's' in e: e['s']=[g for g in([x for x in g if ok(x,None)] for g in e['s']) if g]
            return T
        T[3][0][1]['m']=[[6,six[:40]]];T[3][1][1]['m']=[[4,four[:90]],[6,six[40:]]];T[6][0][1]['m']=[[6,six[::2]],[4,four[1::2]]];T[6][1][1]['m']=[[4,four]];T[1][1][1]['m']=[[6,six],[4,four[::3]]];T[8]=[[384,dict(m=[[4,four[::2]]],s=[a[::7]],new=3)],[640,dict(k=[[0,2],[2,2]],m=[[4,four]])]];T={i:m(t) for i,t in T.items()}
    for i,(p,cap,end) in {1:(217,1100,0),3:(300,700,0),6:(217,1000,0),8:(217,650,470)}.items():
        if i not in T: continue
        x=R[i];x.update(rid=f'r{i}_Tab',prompt_ids=x['prompt_ids'][:p],n_end=cap);x['meta'].update(j='Tab',arm='Tab',M=1<<40,end=end,tab=T[i])
def spec(d0):
    d,_,px=d0.partition('+')
    g=random.Random(162);R=[]
    def row(j,p,cap,end,M,**m):
        i=len(R);R.append(dict(rid=f'r{i}_{j}',group=f'g{i}',prompt_ids=[g.randrange(40) for _ in range(p)],hist=[],kind='Q',t_b=0,actions=[],sched=[[1,['exact' if j=='LzJ' or m.get('x') else 'rsr']]]+[[1<<30,['rsr']]]*(j=='LzJ'),after='free',seed=100+i,n_end=cap,klref=None,meta=dict(j=j,M=M,end=end,arm=j,**m)))
    hk=lambda n:PB+WIN+blk(n)*B2+300000;jk=lambda p:UB+WIN+(blk(p)+1)*B4+1000
    if d=='joint138':
        pm=lambda nb,l=2:dict(fin=[2]*7+[l],nb=nb);far=1<<40
        row('LzJ',217,700,0,12109664+WIN+3*B3);row('PMK',217,420,0,24856416,pmk=pm(16));row('LzO',300,900,0,PB+WIN+9*B2);row('LzD',217,1100,0,PB+WIN+5*B2+1000);row('LzJ',390,900,500,12109664+WIN+4*B3);row('SPs',217,800,0,far);row('PMK',217,1100,0,25904992,pmk=pm(16,4));row('LzD',300,1000,0,PB+WIN+4*B2+1000);row('LzJ',217,1000,0,12109664+WIN+2*B3)
        # dropped blocks need a prompt whose blocks are not dropped
        h=dict(plan='HX1017',cmp='HX1017_u2',mode='gen',pb=PB,kv2='signed',cvt='slope',xb=12109664,smoke=1)
    else:
        row('HKs',217,400,0,hk(620));row('HjK',217,1100,0,jk(217));row('HjK',300,213,0,jk(300));row('HKs',500,900,333,hk(1400));row('HjS',217,900,0,jk(217));row('HKs',217,1000,0,hk(1220));row('HjK',390,800,0,jk(390));row('HjS',217,420,0,1<<40);row('HjK',217,650,470,jk(217))
        if d in TABS:
            a=list(range(768));T1=[[300,dict(s=[a[:5],a[40:60]])],[512,dict(k=[[0,3],[1,2]],new=3)],[640,dict(s=[a[100:500]])],[768,dict(s=[[x for x in a if not(x<5 or 40<=x<60 or 100<=x<500)]],k=[[2,2],[3,2]])]]
            T2=[[256,dict(s=[a[700:768]])],[512,dict(k=[[1,3]])],[896,dict(s=[a[:20]],k=[[0,2]])],[1152,dict(s=[a[20:700]])]];T3=[[384,dict(s=[a[::7]],new=3)],[640,dict(k=[[0,2],[2,2]])]]
            for i,(p,cap,end,T) in {3:(300,700,0,T1),6:(217,1000,0,T2),8:(217,650,470,T3)}.items():
                x=R[i];x.update(rid=f'r{i}_Tab',prompt_ids=x['prompt_ids'][:p],n_end=cap);x['meta'].update(j='Tab',arm='Tab',M=1<<40,end=end,tab=T)
        h=dict(plan='U8',cmp='U8h',ub=UB,plan2='HX1017',cmp2='HX1017_u2',pb=PB,mode='gen',kv2='signed',cvt='slope')
        if d in LOSS:
            h.update(cmp='U8a',plan2='A2',cmp2='A2',pb=6998368)
            for i,t in ((1,300),(3,520),(4,700),(6,257),(8,30)): R[i]['meta']['think']=t      # </think> written: before, at and after conversions; the other rows never
        if d=='joint159m':
            h['mid']=[['U6','U6h'],['U4','U4h']];w2=json.load(open(os.path.join(HERE,'wid158.json')))['HX1017'];u=json.load(open(os.path.join(HERE,'use159b.json')));u6,u4=([x for x in range(768) if u[w][x] and w2[x]<int(w)] for w in '64');p6,p4=u6[::2],[x for x in u4 if x not in u6[1::4]]
            def table(T):      # only the moves a head may make: down, once a token, never after its last width
                at={x:8 for x in a}
                for n,e in T:
                    seen=set()
                    def ok(x,w): v=at[x]>(w or 0) and x not in seen and (w is None or w2[x]<w and bool(u[str(w)][x]));v and (seen.add(x),at.__setitem__(x,w or 0));return v
                    if 'm' in e: e['m']=[[w,q] for w,q in([w,[x for x in q if ok(x,w)]] for w,q in e['m']) if q]
                    if 's' in e: e['s']=[q for q in([x for x in q if ok(x,None)] for q in e['s']) if q]
                return T
            R[3]['meta']['tab']=table([[300,dict(m=[[6,p6[:40]]],s=[a[:20]])],[512,dict(m=[[4,p4[:90]],[6,p6[40:]]],k=[[0,3],[1,2]],new=3)],[640,dict(s=[p4[:30]])],[768,dict(s=[a],k=[[2,2],[3,2]])]])
            R[6]['meta']['tab']=table([[256,dict(m=[[6,p4[::2]],[4,p4[1::2]]])],[640,dict(m=[[4,p4]],k=[[1,3]],s=[p4[1::3]])],[896,dict(m=[[6,p6]])]])
        if d in U164: units(d,R,h,a,px)
    # end-rule rows: a text that is given up to t_b, then goes on
    for j,n,cap in(('LzO' if d=='joint138' else 'HjK',260,520),('LzJ' if d=='joint138' else 'HKs',333,640)):
        row(j,217+len(R),cap,0,1<<40 if j=='HjK' else (PB+WIN+9*B2 if j=='LzO' else 12109664+WIN+2*B3 if j=='LzJ' else hk(860)));x=R[-1];x.update(hist=[g.randrange(40) for _ in range(n-1)]+[40],t_b=n)
        if j=='HjK': x['meta']['M']=jk(217+len(R))
    if d in U164: x=R[9];p=len(x['prompt_ids']);x.update(rid='r9_Tab');x['meta'].update(j='Tab',arm='Tab',M=1<<40,tab=[[p,dict(l=[ev(5,3)],s=[a[3:50]])],[256,dict(l=[ev(5,2),ev(44,2)])],[384,dict(l=[ev(u,3) for u in range(20,40)],s=[a[300:420]])],[640,dict(l=[ev(20,2)])]])
    if px: [x.update(rid=x['rid']+'R') or x['meta'].update(j='HkR',M=1<<40) for x in R if x['meta']['j']!='Tab']      # nothing goes down: the only kind beside units this store takes
    if d in LOSS: [x['meta'].update(res='A2F',gate=1) for x in R]
    for x in R: x['meta']['end']=x['meta']['end'] or 1<<30
    return dict(h,rows=R)
def one(d,f,o,mode):
    S=json.load(open(f));d,_,px=d.partition('+');N=len(S['rows']);os.environ.update(J115_CHK='1',E190_LAM='32',E190_EPS='0.2',E191_CMP=S['cmp'],E168_PLAN=PT[S['plan']],E194_PLANB=PT[S.get('plan2','HX1017')],E194_CMPB=S.get('cmp2','HX1017_u2'),E194_COPY='0');sys.argv=[d+'.py','--spec',f,'--out',o,'--no-graph']
    if mode=='old':
        os.environ['E93_MF']=str(N)
        if d in TABS: import importlib;t,F=importlib.import_module(d).text()
        else: F=os.path.join(HERE,d+'.py');t=open(F).read()
        g=dict(__name__='drv',__file__=F);exec(compile(t,d,'exec'),g);main0=g['BR'].main
    elif mode=='pk':      # joint163.py's (joint164p.py's) own file, with the stub put in before main()
        J3,SH=('joint164p.py','cpu164p') if px else ('joint163.py','cpu163');os.environ.update(PKV163='1',PKV164='1',RF_STORE='packed');f3=os.path.join(HERE,J3);q=open(f3).read();a="__file__=_p;exec(";assert q.count(a)==1;import importlib;importlib.import_module(SH).shim()
        def st(g): stub(g,d,S['rows'],int(os.environ['E93_MF']),o);g['J'].nk=34      # 6 looks at the attention kernel are enough here (cpu163.py tests it)
        b=";setup(globals());main()";sys.argv=[J3,'--base','refill162c.py','--driver',d]+sys.argv[1:];g=dict(__name__='__main__',__file__=f3,STUB=st);exec(compile(q.replace(a,f"assert _s.count({b!r})==1;_s=_s.replace({b!r},';setup(globals());STUB(globals());main()');"+a),f3,'exec'),g);assert type(g['J'].ov).__name__=='Store' and g['J'].nk>34
        json.dump(DIG,open(o+'.dig.json','w'));print('[cpu162] run complete',d,mode,flush=True);return
    else:
        import refill162c as M;M.RF.driver=d;M.plan(S);t,F=M.text(d);g=vars(M);g.update(__name__='refill162c_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g)
    stub(g,d,S['rows'],int(os.environ['E93_MF']),o);assert mode=='new' or g['BR'].main is main0;
    try: g['main']()
    except Kill: json.dump(DIG,open(o+'.dig0.json','w'));print('[cpu162] stopped as asked',flush=True);sys.exit(9)
    if os.path.exists(o+'.dig0.json'):
        z=json.load(open(o+'.dig0.json'));assert all(DIG.get(k,v)==v for k,v in z.items()),'a row that ran twice';DIG.update(z)
    json.dump(DIG,open(o+'.dig.json','w'));print('[cpu162] run complete',d,mode,flush=True)
def dry(f):
    """a spec up to the first call of the engine: names, plans, sizes, the driver's own checks and install"""
    S=json.load(open(f));d=S['driver'];os.environ.update(E190_LAM='32',E190_EPS='0.2',E191_CMP=S['cmp'],E168_PLAN=PT[S['plan']],E194_PLANB=PT[S.get('plan2','HX1017')],E194_CMPB=S.get('cmp2','HX1017_u2'),E194_COPY='0');sys.argv=[d+'.py','--spec',f,'--out','/tmp/dry162']
    import refill162c as M;M.RF.driver=d;M.plan(S);t,F=M.text(d);g=vars(M);g.update(__name__='refill162c_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g)
    class Done(Exception): pass
    def stop(): raise Done
    def bm(): g['BN'].install();raise Done
    g['BN'].main,g['BR'].main=bm,stop
    try: g['main']();sys.exit('the engine was never called')
    except Done: assert len(g['J'].rows)==M.RF.MF==S['mf'] and M.RF.lists['rows'] is g['J'].rows;print('[cpu162 dry]',os.path.basename(f),d,len(S['rows']),'rows in',M.RF.MF,'slots PASS',flush=True)
DIG={}
share=lambda L,w:len(L.b)*L.u.count(w)/64 if getattr(L,'unit',False) else L.b.count(w)
class Kill(Exception): pass
def stub(g,d,rows,N,out):
    """engine of N slots whose values depend on the row alone"""
    import contextlib,numpy as np,torch,packed98 as P,state98f as SF,statecodecs as SC,gdn126 as G,trishim190 as TR,fitref168
    torch.set_grad_enabled(False);f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];t=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:t(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163;g['CPUT']=True;assert g['CHK']
    BR,BN,C,EI,EF,J,R,d170,chunk169,tgt,S8=(g[k] for k in('BR','BN','C','EI','EF','J','R','d170','chunk169','tgt','S8'));V2=g.get('V2');W=V2.W if V2 else None;S158=g.get('S158');XL=g.get('XL');MD=S158 is not None and hasattr(S158,'own_mat');KILL=int(os.environ.get('CPU162_KILL','0'));cp=torch.device('cpu');u8=torch.uint8;z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t);QN=('qp','qps','qv','qvs')
    form=lambda f:{q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(f,map_location='cpu',weights_only=False)['plan'].items()};pl=form(os.environ['E168_PLAN']);lay={q:G.Lay(*pl[q],cp) for q in range(24)}
    st={q:dict(codes=z(N,L.NB,t=u8),aux=z(N,L.NA,t=torch.float16),qp=z(N,8,32,128,t=u8),qps=z(N,8,32),qv=z(N,8,32,128,t=u8),qvs=z(N,8,32),f32=z(N,32,128,128),mode=torch.ones(N,dtype=torch.int32)) for q,L in lay.items()}
    gen=torch.Generator().manual_seed(1);X=[{q:(torch.randn(32,128,6,generator=gen)@torch.randn(32,6,128,generator=gen))*.3+.2*torch.randn(32,128,128,generator=gen) for q in range(24)} for _ in range(2)]
    base=types.SimpleNamespace(plan=pl,_pd={},group=32);ss=types.SimpleNamespace(lay=lay,dev=cp,base=base,fast_kind='S2_GGA_PW',eng_rec=list(range(24)),li_of=list(range(24)),check=False,prefill_pw={q:dict(O=X[0][q][None]) for q in range(24)},pre_codes={})
    jn=SF.FastStore.join
    while jn.__closure__ and any(callable(q.cell_contents) for q in jn.__closure__): jn=next(q.cell_contents for q in jn.__closure__ if callable(q.cell_contents))
    ss.join=lambda sl,r,c1:jn(ss,sl,r,c1);d170.TT=d170.SB=z(N,t=torch.int32);C.CS.clear();cu=torch.cuda;cu.synchronize=lambda *a:None;cu.mem_get_info=lambda *a:(1<<36,1<<36);cu.get_device_name=lambda *a:'cpu';cu.max_memory_allocated=lambda *a:0
    att=list(range(3,32,4));e0=types.SimpleNamespace(probe={i:dict(kind='static',bk=3,bv=3) for i in att},nkv=4,hd=256,dev=cp,capture=None);noise=g['data'](torch.Generator().manual_seed(0),1999);num=lambda x:zlib.crc32(x['rid'].encode());col=lambda x,n:noise[:,(n*7+13*(num(x)%997))%1999];memo={};CUR={};byid={tuple(x['prompt_ids']):x for x in rows};assert len(byid)==len(rows);g['KN'].update(split=g['st_split'],ring=g['st_ring'],merge=g['st_merge']);EI.attend_arena_i=g['st_f0']
    logits=lambda x,n,s:(torch.randn(50,generator=torch.Generator().manual_seed(num(x)*7+n))+s*torch.arange(50)/50).index_put_((torch.tensor([48,49,40]),),torch.tensor([-99.,99. if n>=x['meta']['end'] else -99.,199. if n==x['meta'].get('think') else -1.]))
    def pf(ids):
        x=CUR['x']=byid[tuple(ids)];e=-(-len(ids)//128);fp=BR.B.FP['on'];d170.TC.clear();d170.TC.update({q:1 if fp else e for q in range(24)});two=base.plan is not pl;v=num(x)%2;CUR['two']=two
        if V2:
            if (two,e,v) not in memo:
                memo[two,e,v]={}
                for q in range(24): d170.CUR.update(layer=q,t=e-1);b,w=base.plan[q];_,zz,rf,c,_=SC.fit_codes(X[v][q][None],b,w,32,None);memo[two,e,v][q]=(None,zz,rf,c,b)
            ss.pre_codes=memo[two,e,v]
        return types.SimpleNamespace(layers=[types.SimpleNamespace(recurrent_states={0:X[v][q][None]}) for q in range(24)]),logits(x,0,.3*two)[None]
    def slices(eng,Tmax):
        Tc=P.up(Tmax,1024);lys={i:P.ArenaLayer(e0,i,Tc) for i in att};sl=types.SimpleNamespace(state={'S':st},items=[None]*N,lens=torch.zeros(N,dtype=torch.long),done={},rows=[None]*N,cache=types.SimpleNamespace(layers=lys),meta_h=torch.tensor([3,3,Tc],dtype=torch.int32).expand(8,N,3),set_meta=lambda r:None);J.arg.update({i:(1/16,(Tc+1023)//1024) for i in att});sl.fresh=True
        def join(r,c1,L):
            x=CUR['x'];gq=torch.Generator().manual_seed(num(x));assert sl.items[r] is None and int(sl.lens[r])==0 and r not in sl.done and r not in J.led
            if V2: ss.join(sl,r,c1)
            else:
                for q in range(24): st[q]['f32'][r]=c1.layers[q].recurrent_states[0][0]
            d170.TT[r]=d170.TC[0]
            for q in range(24):
                D=W.d[q] if V2 and CUR['two'] else st[q]
                if V2: O=st[q] if CUR['two'] else W.d[q];assert not O['codes'][r].any() and D['codes'][r].any() and not O['qp'][r].any(),('the other store is not empty',r,q)
                for n in QN: D[n][r]=torch.randint(0,100,D[n][r].shape,generator=gq).to(D[n].dtype)
            t=eng._target(L);sl.lens[r]=L;sl.done[r]=t;sp=eng.specs_of(L);sl.rows[r]={i:[P.stages_of(sp[i],Tc)[0],[],0] for i in att};f=lambda o,k,a,b:torch.stack([col(x,o+n+k) for n in range(a,b)],1)
            for k,i in enumerate(att):
                for ro in 'KV': assert k>0 or int(J.ov.by[r])==0 and not (J.ov.width(r) if hasattr(J.ov,'width') else J.ov.n[:,r]).any() if hasattr(J.ov,'by') else not any(a[r].any() for a in J.ov[i]),('second arena not empty',r)
                if t: lys[i].put_all(r,'K',3,Tc,f(0,k,0,t));lys[i].put_all(r,'V',3,Tc,f(5,k,0,t))
                p=torch.arange(t,L)%256;lys[i].wk[r][:,p]=f(0,k,t,L);lys[i].wv[r][:,p]=f(5,k,t,L)
            sl.fresh=True
        sl.join=join;return sl
    pend=[];NS=[0]
    def seen(M):      # rows converted after this step: the next step's kernel decode is held against the torch decode
        f=M.convert
        def convert(e,sl,r,*b): pend.append(r);return f(e,sl,r,*b)
        M.convert=convert
    if V2: seen(S158 or V2)
    class Eng:
        def attend(s,*a,**k): raise AssertionError
        _target=staticmethod(lambda n:128*tgt(n));pad_id=0;use_graph=False;slice_cls=staticmethod(slices)
        def step(s,sl,toks,m=None):
            live=[r for r in range(N) if sl.items[r] is not None];on=torch.tensor([x is not None for x in sl.items]);assert m in(None,N)
            if V2:
                C.BUF.setdefault('Y',z(N,32,128,128))
                if XL: XL.TE=40;ax=[(D[q]['aux'],D[q]['aux'].clone()) for D in(st,W.d,*((m_.d for m_ in S158.X.M) if MD else ())) for q in range(24)];[g['xl_layer'](q,lay[q],st[q]) for q in range(24)]
                for q in range(24):
                    if MD:
                        G_=S158.gates(q,st[q]);ga,gb=G_[:2];C.CS.setdefault(q,(None,z(N,32,5)))[1][...,0]+=ga>=2;W.cs[q][...,0]+=gb>=2;k=sum((x>=2).int() for x in G_);assert bool((k[on]==1).all()) and not bool(k[~on].any()),'a head without a store or in two'
                        for m_,x in zip(S158.X.M,G_[2:]): m_.cs[q][...,0]+=x>=2
                        continue
                    if S158: ga,gb=S158.gates(q,st[q])
                    else: ga,gb=(a['mode'][:,None].expand(N,32) for a in(st[q],W.d[q]))
                    C.CS.setdefault(q,(None,z(N,32,5)))[1][...,0]+=ga>=2;W.cs[q][...,0]+=gb>=2;assert not ((ga>=2)&(gb>=2)).any() and bool(((ga>=2)|(gb>=2))[on].all()) and not bool(((ga>=2)|(gb>=2))[~on].any()),'a slot without a row is written, or a row nowhere'
                W.cnt.add_((W.d[23]['mode']>=2).int());y=set(pend)|(set(live) if XL else set());pend.clear()
                for r in y:
                    if sl.items[r] and MD: C.BUF['Y'][r]=S158.own_mat(S158.stores(st),r,23,int(d170.TT[r])-1,True)
                    elif sl.items[r]: C.BUF['Y'][r]=torch.where((gb[r]>=2)[:,None,None],V2.SW.mat(W.L[23],W.d[23],r,23,int(d170.TT[r])-1),V2.SW.mat(lay[23],st[23],r,23,int(d170.TT[r])-1))
                if XL: [x.copy_(y_) for x,y_ in ax]      # the stub writes no new codes
                if sl.fresh: [st[q]['f32'].fill_(float('nan')) for q in range(24)]      # nothing may read an exact copy
            else:
                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1
                for r in live:
                    if int(st[7]['mode'][r])==0: x=st[7]['f32'][r];assert torch.equal(x.half().float(),x),'the step reads more than FP16'
                st[7]['f32'].mul_(1.0001)
            sl.fresh=False;d170.TT.add_(1);lg=[]
            for r in range(N):
                it=sl.items[r]
                if it is None: lg.append(torch.zeros(50));continue
                n=int(sl.lens[r]);assert int(toks[r])==it['_gen'][-1] and n==len(it['ids'])+len(it['_gen'])-1;L=J.led[r];h=float(sum((S158.X.at[q][r]>0 if MD else S158.X.hb[q][r]).float().mean() for q in range(24)))/24 if S158 else float(not L.x);lg.append(logits(it['x'],len(it['_gen']),.3*h+.05*share(L,3)+.11*share(L,2)));sl.lens[r]+=1
                for k,i in enumerate(att): y=sl.cache.layers[i];y.wk[r][:,n%256]=col(it['x'],n+k);y.wv[r][:,n%256]=col(it['x'],n+k+5)
            EF.EngineF._pack_rows(s,sl)
            for r in live:
                n=int(sl.lens[r])
                if n%128==0:
                    c=k=0
                    for q in range(24):
                        for a in([st[q],W.d[q]]+([m_.d[q] for m_ in S158.X.M] if MD else []) if V2 else [st[q]]):
                            for w in('codes','aux',*QN): c=zlib.crc32(a[w][r].contiguous().view(u8).numpy(),c)
                        if not V2 and int(st[q]['mode'][r])==0: c=zlib.crc32(st[q]['f32'][r].numpy(),c) if q==7 or n%512==0 else c
                    for i in att:
                        for ro in 'KV': k=zlib.crc32(g['oget'](i,r,ro,0,J.T2//128).contiguous().view(u8).numpy(),k)
                        for u in (g['view'](sl.cache.layers[i],r,'K',0,len(J.led[r].b)-J.led[r].a) if len(J.led[r].b)>J.led[r].a else ()): k=zlib.crc32(u.contiguous().view(u8).numpy(),k)
                    DIG[f"{it_name(sl,r)}:{n}"]=[c,k,int(d170.TT[r])]
            NS[0]+=1
            if NS[0]==KILL: raise Kill
            return torch.stack(lg)
    it_name=lambda sl,r:sl.items[r]['x']['rid'];eng=Eng();vars(eng).update(state_store=ss,dev=cp,prefill=pf,att=att,nkv=4,hd=256,graph_info=dict(failed=None,replays=1),specs_of=lambda L:S8.specs_static(att,[3]*8,[3]*8));EF.EngineF._pack_rows=lambda s,sl:P.EngineArena._pack_rows(s,sl);EI.build=lambda *a,**k:(eng,contextlib.nullcontext);assert BR.EI is EI and BN.EI is EI
    BR.lib97=types.SimpleNamespace(load=lambda:(None,types.SimpleNamespace(convert_tokens_to_ids=lambda t:40,eos_token_id=48),types.SimpleNamespace(context=contextlib.nullcontext),None));BR.H=types.SimpleNamespace(Engine=lambda m:types.SimpleNamespace(att=att));BR.G98=types.SimpleNamespace(resolve=lambda k:(k,None,None,None));BR.EU=types.SimpleNamespace(bytes_row=lambda *a:1);BR.M=types.SimpleNamespace(IM_END=49)
def cmp(f,a,b):
    import numpy as np;X=json.load(open(f))['rows'];A_,B_=([json.loads(l) for l in open(o)] for o in(a,b));bad=[]
    for x,u,v in zip(X,A_,B_): bad+=[(x['rid'],k) for k in u if u[k]!=v[k]]
    assert len(A_)==len(B_)==len(X);p,q=(json.load(open(o+'.dig.json')) for o in(a,b));bad+=[('crc',k) for k in set(p)|set(q) if p.get(k)!=q.get(k)];nz=0
    for k in('.j107.npz','.s158.npz','.s159.npz','.loss.npz','.u164.npz','.sw.npz','.rsr.npz','.cmp.npz'):
        if not os.path.exists(a+k): assert not os.path.exists(b+k),k;continue
        P,Q=np.load(a+k),np.load(b+k);assert sorted(P)==sorted(Q)
        if 'smp' in P: P,Q=dict(P),dict(Q);[x.__setitem__('smp',x['smp'][np.lexsort((x['smp'][:,0],x['smp'][:,1]))]) for x in(P,Q)]
        for n in P: nz+=1;P[n].dtype.kind in'OUS' and (P[n]==Q[n]).all() or P[n].dtype.kind not in 'OUS' and np.array_equal(P[n],Q[n],equal_nan=True) or bad.append((k,n))
    return bad,len(p),nz,[len(u['gen']) for u in A_],np.load(a+'.j107.npz')['state'].tolist()
def allrun(D):
    os.makedirs(W0,exist_ok=True);fail=0;P=[]
    for d in D:
        px='+' in d;pk=px or d not in(*U164,'joint138');S=spec(d);f=f'{W0}/{d}.json';json.dump(S,open(f,'w'));T=dict(S,mf=3);json.dump(T,open(f'{W0}/{d}_b.json','w'));json.dump(dict(S,mf=11),open(f'{W0}/{d}_c.json','w'));T=json.loads(json.dumps(T));[x['meta'].update(len0=x['n_end']+7*(i%3)) for i,x in enumerate(T['rows'])];json.dump(T,open(f'{W0}/{d}_d.json','w'))
        V=dict(os.environ,OMP_NUM_THREADS=os.environ.get('CPU162_T','2'),MKL_NUM_THREADS=os.environ.get('CPU162_T','2'));V.pop('RF_SAVE',None)
        for k in('d_','e','f'): shutil.rmtree(f'{W0}/{d}_keep_{k}',ignore_errors=True)
        [os.remove(x) for x in glob.glob(f'{W0}/{d}_?.jsonl*')]
        def go(k,mode,sp,log='',**e): return subprocess.Popen([sys.executable,'-u',os.path.join(HERE,'cpu162c.py'),'one',d,f'{W0}/{d}{sp}.json',f'{W0}/{d}_{k}.jsonl',mode],stdout=open(f'{W0}/{d}_{k}{log}.log','w'),stderr=subprocess.STDOUT,env=dict(V,**e))
        def end(P):
            nonlocal fail
            for k,q,want in P:
                if q.wait()!=want: fail+=1;print('[cpu162] FAIL',d,k,'\n'+'\n'.join(l[:600] for l in open(q.log).read().splitlines()[-14:]),flush=True)
        def st(k,*a,want=0,log='',**e): q=go(k,*a,log=log,**e);q.log=f'{W0}/{d}_{k}{log}.log';return k,q,want
        sv=dict(RF_SAVE=f'{W0}/{d}_keep_e')
        end([st('a','old',''),st('b','new','_b'),st('c','new','_c'),st('d','new','_d',RF_SAVE=f'{W0}/{d}_keep_d_')])
        end([st('e','new','_b',want=9,log='0',CPU162_KILL='1300',**sv)]+([st('f','pk','_b',RF_SAVE=f'{W0}/{d}_keep_f')] if pk else []));end([st('e','new','_b',**sv)])
        for k in 'bcde'+('f' if pk else ''):
            if not all(os.path.exists(f'{W0}/{d}_{q}.jsonl.dig.json') for q in('a',k)): print('[cpu162]',d,k,'no output to compare');continue
            t=open(f'{W0}/{d}_{k}.log').read();i=json.load(open(f'{W0}/{d}_{k}.jsonl.info.json'))
            if k=='d': X=json.load(open(f'{W0}/{d}_a.jsonl.info.json'));L=[json.loads(l) for l in open(f'{W0}/{d}_d.jsonl')];[x['meta'].pop('len0') for x in L];open(f'{W0}/{d}_d.jsonl','w').write(''.join(json.dumps(x)+'\n' for x in L))
            bad,n,nz,le,sx=cmp(f,f'{W0}/{d}_a.jsonl',f'{W0}/{d}_{k}.jsonl');fail+=bool(bad);r=i['refill'];print(f'[cpu162] {d} {dict(b="3 slots",c="11 slots",d="3 slots, longest first",e="stopped and started again",f="packed store")[k]}: tokens {le}, conversions at {sx}; slots of the rows {[v[0] for v in r["rows"]]}, steps {i["steps"]}, occupancy {r["occupancy"]:.2f}; {n} states and caches, {nz} record arrays against br185.main with 11 slots; rows taken over {len(r["saved"])}:','the same PASS' if not bad else f'FAIL {len(bad)} {bad[:12]}',flush=True)
    print('[cpu162]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1]
    if m=='text':
        os.environ.update(E93_MF='3');import refill162c as M
        for d in M.DRV: t,F=M.text(d);compile(t,d,'exec');print('[cpu162] text',d,len(t),'PASS')
    elif m=='one': one(*sys.argv[2:6])
    elif m=='dry': dry(sys.argv[2])
    else: allrun(sys.argv[2:] or ['joint159','joint161','joint159m','joint164','joint164m','joint164+p','joint144','joint138'])
