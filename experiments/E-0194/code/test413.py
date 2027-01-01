"""test413.py (step 413; CPU, no card, about a minute): the state cuts in the pool against the present layout, and the two drivers' texts with state413. usage: python test413.py   (torch CPU, as test365.py)
 cuts  test365.py's world and events (imported). REF = state159b.convert on separate stores. Beside it two pools (state276.Store6, layout state276c.lay6 / plan): ONE = state276.convert head group by group,
       GRP = cut365.cut as state413.grouped() changes it. After every event, for every row, layer and head: store, codes, scales, queue bytes = REF's; arr, err, cs, st, W.sw, returned errors, pended matrices too; every 1,024 B of
       a pool has one owner, its widths = the stores'. Negative: cut365 as it is, and with the copy but without st.cut(), are both seen.  NOT covered: kernels, CUDA fit (test365's stand-in), KV pages, claim()
 text  the text of joint371 (refill413 --base refill371o) and joint214 (--base refill346) as refill179k makes it: compiles; state413 is bound before the driver's install(), its calls are in"""
import os,sys,copy,types,inspect,subprocess,numpy as np,torch
sys.dont_write_bytecode=True;C=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,C)
def cuts():
    import test365 as T
    del sys.modules['pkv179k']
    import state276 as Z,state276c as ZC,state413 as P,cut365 as K,pkv179k as PK
    S,W,H,MF,NL=T.S,T.W,T.H,T.MF,T.NL;QN=T.QN;cpu=torch.device('cpu')
    torch.cuda.reset_peak_memory_stats=lambda *a:None;torch.cuda.memory_allocated=lambda *a:0;Z._mx=lambda *a:0
    PR=sys.modules['pre126'];PR._plan=ZC.plan;Z.NL=NL;Z.G.update(S158=S,PR=types.SimpleNamespace(_plan=ZC.plan,_PL={}));Z.T.joint=True
    idx0,idx1,conv0=S.idx,Z.idx,S.convert;assert PK.Store is not None
    # ---- a pooled copy of a fresh world
    def pooled(a):
        b=copy.deepcopy(a);st=Z.Store6(list(range(NL)),MF,2,(8,8),cpu)
        def relay(p):
            L=T.lay(p)
            for l in L: ZC.lay6(L[l],cpu)
            return L
        def d6(l,mode): return dict(codes=st.reg[l],aux=st.reg16[l],**st.q[l],mode=mode.clone())
        use(a);L8=a['X']['eng'].state_store.lay;P8=relay(T.plan(8))
        for l in range(NL):
            for r in range(MF):
                for h,((_,co,ao,nb,na),(_,c2,a2,_,_)) in enumerate(zip(L8[l].heads,P8[l].heads)):
                    col=int(ZC.plan(P8[l],cpu)[8][2][h][128]);assert na==256 and col==a2+128
                    st.reg[l][r,c2:c2+nb]=a['st'][l]['codes'][r,co:co+nb];st.reg16[l][r,a2:a2+128]=a['st'][l]['aux'][r,ao:ao+128];st.reg16[l][r,col:col+128]=a['st'][l]['aux'][r,ao+128:ao+256]
                for q in QN: st.q[l][q][r]=a['st'][l][q][r]
        b['st']={l:d6(l,a['st'][l]['mode']) for l in range(NL)};b['eng'].state_store.lay=P8
        b['W']['L']=relay(T.plan([4,3]*16));b['W']['d']={l:d6(l,a['W']['d'][l]['mode']) for l in range(NL)}
        for m,o in zip(b['X']['M'],a['X']['M']): p=T.plan(m.wid);m.L=relay(p);m.d={l:d6(l,o.d[l]['mode']) for l in range(NL)};m.stub=T.stub(p,m.L)
        b['pool']=st;return b
    def use(w):
        T.use(w);pool=w.get('pool');Z.T.st=pool;S.idx=idx1 if pool is not None else idx0
    def sl_of(w,lens,items): return types.SimpleNamespace(state=dict(S=w['st']),lens=lens,items=items)
    def head(w,k,l,r,h):
        """codes, scales, queue of one head of store k, bytes"""
        L=(w['eng'].state_store.lay,w['W']['L'],*(m.L for m in w['X']['M']))[k][l];d=T.stores_of(w)[k][l];b,co,ao,nb,na=L.heads[h];hs,ci,ai=ZC.plan(L,cpu)[b];i=int((hs==h).nonzero()[0,0])
        return [T.raw(d['codes'][r][ci[i]]),T.raw(d['aux'][r][ai[i]]),*(T.raw(d[q][r][:,h]) for q in QN)]
    def same(a,b,what):
        for l in range(NL):
            assert torch.equal(a['X']['at'][l],b['X']['at'][l]),(what,'at',l)
            for r in range(MF):
                for h in range(H):
                    k=int(a['X']['at'][l][r,h])
                    for n,x,y in zip(('codes','scales',*QN),head(a,k,l,r,h),head(b,k,l,r,h)): assert torch.equal(x,y),(what,n,'row',r,'layer',l,'head',h,'store',k,int((x!=y).sum()) if x.shape==y.shape else (x.shape,y.shape))
                    assert b['pool'].hw[r,32*l+h]==(w:=(8 if k==0 else T.plan([4,3]*16)[l][0][h].item() if k==1 else b['X']['M'][k-2].wid)),(what,'width in the pool',r,l,h,w)
            for m,o in zip(a['X']['M'],b['X']['M']): assert torch.equal(m.cs[l],o.cs[l]) and torch.equal(m.st[l],o.st[l]),(what,'cs / st',l)
        assert np.array_equal(a['X']['arr'],b['X']['arr']) and a['X']['err'].tobytes()==b['X']['err'].tobytes(),(what,'arr / err')
        assert a['X']['n0']==b['X']['n0'] and a['W']['sw']==b['W']['sw'] and sorted(a['pend'])==sorted(b['pend']),(what,'n0 / sw / rows pended')
        for r in a['pend']: assert torch.equal(a['pend'][r],b['pend'][r]),(what,'pend',r)
        assert b['pool'].owners(),(what,'a 1,024 B of the pool has two owners or none')
    def run(events,seed,grp=True,every=1):
        K.EVERY=every;K.reset();PR._plan=ZC.plan
        d170=T.d170;a=T.world();one=pooled(a);many=pooled(a) if grp else None;rng=np.random.default_rng(seed);bad=[];calls=[];nh=0
        g=dict(S158=S,V2=T.V2,J=types.SimpleNamespace(bad=bad),tally=lambda n,e,ok=None:calls.append((n,bool(ok))))
        for ev_no in range(events):
            d170.TT=torch.tensor(rng.integers(1,4000,MF),dtype=torch.int32);lens=rng.integers(200,4000,MF);items=[dict(_gen=[0]*int(rng.integers(1,500)),x=dict(rid=f'row{r}')) for r in range(MF)]
            rows=sorted(rng.permutation(MF)[:int(rng.integers(1,MF+1))].tolist()) if ev_no else list(range(MF));todo=[]
            for r in rows:
                c=T.groups(rng,np.concatenate([a['X']['at'][l][r].numpy() for l in range(NL)]).astype(int))
                if c: todo.append((r,c))
            if not todo: continue
            old={};S.convert=conv0;use(a);a['pend'].clear()
            for r,c in todo: old[r]=[conv0(a['eng'],sl_of(a,lens,items),r,x,int(lens[r]),False,g['tally'],bad) for x in c]
            T.keep(a)
            use(one);one['pend'].clear()
            for r,c in todo:
                for x,e in zip(c,old[r]): q=Z.convert(one['eng'],sl_of(one,lens,items),r,x,int(lens[r]),True,g['tally'],bad);assert q.tobytes()==e.tobytes(),('returned errors, one by one',ev_no,r)
            T.keep(one);same(a,one,f'one by one, event {ev_no}')
            if grp:
                use(many);many['pend'].clear();S.convert=Z.convert;sl=sl_of(many,lens,items);K.ahead(g,many['eng'],sl,{r:(0,0,0,0,[],c) for r,c in todo},False)
                for r,c in todo:
                    for x,e in zip(c,old[r]):
                        q=K.convert(S,many['eng'],sl,r,x,int(lens[r]),False,g['tally'],bad);assert q.tobytes()==e.tobytes(),('returned errors, grouped',ev_no,r)
                    assert K.fresh(r)
                T.keep(many);assert not K.B.ready;same(a,many,f'grouped, event {ev_no}')
                assert np.array_equal(one['pool'].hw,many['pool'].hw) and all(sorted(one['pool'].own[k][r])==sorted(many['pool'].own[k][r]) for k in(0,1) for r in range(MF)),('freed pages differ',ev_no)
            assert not bad and all(ok for _,ok in calls),(ev_no,bad[:3],[n for n,ok in calls if not ok][:3]);nh+=sum(len(q) for _,c in todo for q,_ in c)
        S.convert=conv0;return nh,len(calls),a
    def fails(text):
        try: run(3,7)
        except AssertionError as e: return str(e)[:140]
        raise SystemExit('test413 FAIL: not seen: '+text)
    n,c,_=run(5,1,grp=False);print(f'[test413] one by one in the pool = present layout: 5 events, {n} head moves, {c} checks true')
    cut0=K.cut
    K.EVERY=1;x=fails('cut365 as it is on the pool');print('[test413] negative, cut365 as it is:',x);K.cut=cut0
    subs=P.SUBS;P.SUBS=subs[:1];K.pooled413=False;P.grouped();x=fails('no st.cut()');print('[test413] negative, no page given back:',x)
    K.cut=cut0;P.SUBS=subs[1:];K.pooled413=False;P.grouped();x=fails('a check copy a store');print('[test413] negative, a check copy a store as before:',x)
    K.cut=cut0;P.SUBS=subs;K.pooled413=False;P.grouped()
    for ev,seed,every in((9,1,1),(6,4,2)):
        n,c,_=run(ev,seed,every=every);print(f'[test413] grouped in the pool = one by one = present layout: {ev} events (full check every {every}), {n} head moves, {c} checks true, {P.G["heads"]} heads given back so far')
    print('test413 cuts PASS')
def text():
    import state413,hook346,state276
    for d,base in(('joint371','refill371o.py'),('joint214','refill346.py')):
        code=f"""
import sys,os;sys.dont_write_bytecode=True;sys.path.insert(0,{C!r})
sys.argv=['x','--base',{base!r},'--driver',{d!r},'--spec','s','--out','o'];os.environ['E346_BASE']={'refill371.py' if d=='joint371' else 'refill214.py'!r}
f=os.path.join({C!r},'refill413.py');g=dict(__name__='gen',__file__=f);exec(compile(open(f).read(),f,'exec'),g)
t,_=g['text']({d!r});compile(t,{d!r},'exec');b=t.index('import state413 as Z6;Z6.bind(globals())')
for w in ('Z6.make(globals(),eng,rows)','Z6.same(J,r,L);','Z6.finish(out)',"hook346').on(globals(),eng)"): assert t.count(w)==1,(w,t.count(w))
i=[t.index(w) for w in ('S158.install(','.install(len(rows)') if w in t];assert not i or b<min(i),'bound after install()'
if {d!r}=='joint371':
    for w in ("cut365').ahead(","cut365').convert(","cut365').fresh(","d371').hook(globals())",'return Z6.matrix(S,r,z)',"c=dq and (CHK or r==0);ce=conv(",'e=ce;'): assert t.count(w)==1,(w,t.count(w))
print('[test413] text of',{d!r},': compiles,',len(t.splitlines()),'lines; bound before install; calls in;',len(i),'install calls after it')
"""
        r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=dict(os.environ,E170_DM='1',PYTHONDONTWRITEBYTECODE='1'));print(r.stdout.strip()[-900:]);assert r.returncode==0,r.stderr[-2500:]
    print('test413 text PASS')
if __name__=='__main__':
    if sys.argv[1:]!=['text']: cuts()
    text();print('test413 PASS')
