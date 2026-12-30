"""mk9b.py STAGE (host, numpy; port9b.md): the 9B's inputs, made by the 4B's own functions pointed at the 9B's tree (root9b.sh). Nothing of the 4B is written. State and KV have the same shapes on both models (24 x 32 heads of 128 x 128, 8 x 4 KV heads), so bytes, caps and ledger are the 4B's
  texts   r104_0, r104_1 = the 32 calibration texts of the prices: the 4B's 32 prompts with the 9B's own text (q9/text); a prompt whose text is too short, or that the 9B's write laws were fitted on, is replaced by the next spare one of the same pool (q9_mk.py's rule). 8,193 tokens each
  seed    counter specs of step 268 / 269 without prices (same prompts, seeds, limits: the tokenizer files are the same bytes) and the smokes' texts
  plans   GGA + PW widths of the 9B from ITS gradient costs (q9/calib): mean 4, 5, 6 bit (mk214.plan), the split that fills each cap (sched179.gga); wid9b.json, wid214.json in the tree
  const   after the four law jobs: U{w}u, U{w}z, U8z, A2 (mk185.const, mk187.const, composition by width), the law files the price program reads
  prices  after the price jobs: state part in the names sched179.load asks for
  specs   after prices, plans: X N A H I G at .50 (H) and .60 (K) (mk269b.py, mk269c.py run as they are; G as mk295gf.py), smokes s179y s179n s179a
  check   every spec against the 4B's of the same name: only the fields a price or a plan decides may differ; bytes of every row by hand formula"""
import os,sys,json,shutil,runpy,glob
A4='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=os.environ.get('R9B',A4+'E-0194/q9root/');SP4,SP=A4+'E-0191/specs/',R+'E-0191/specs/';Q=R+'E-0194/q9/';CO=R+'E-0191/out/coef/'
os.environ.update(MK179_SPECS=SP.rstrip('/'),MK185_ROOT=R,MK187_ROOT=R);H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import numpy as np
J=lambda f:json.load(open(f));END=8192
def put(f,d):
    t=json.dumps(d)
    if os.path.exists(f): assert open(f).read()==t,f+' is on file with other content';return
    open(f+'.part','w').write(t);os.replace(f+'.part',f)
def same(f,g):
    if not os.path.exists(g): shutil.copyfile(f,g)
def texts():
    T={x['hid']:x for x in map(json.loads,open(Q+'text/texts.jsonl'))};n=lambda h:len(T[h]['prompt_ids'])+len(T[h]['gen']);used={k:{r['group'] for r in J(Q+f'specs/{k}.json')['rows']} for k in('law','rsr','gate')};no=set().union(*used.values());old={}
    for s in(0,1):
        for r in J(SP4+f'r104_{s}.json')['rows']:
            if r['meta']['arm']=='E': old[r['group']]=r
    assert len(old)==32;keep=[h for h in sorted(old) if n(h)>END and h not in no];spare=[h for h,x in T.items() if x['set']=='dEE' and h not in old and h not in no and n(h)>END];o=[]
    for h in sorted(old):
        g=h if h in keep else next(s for s in spare if T[s]['task']==T[h]['task'] and s not in o);x=T[g];assert h!=g or x['prompt_ids']==old[h]['prompt_ids'];o.append(g);p=len(x['prompt_ids']);m=END+1-p
        old[h]=dict(old[h],rid=g+'_E',group=g,prompt_ids=x['prompt_ids'],hist=x['gen'][:m],t_b=m,n_end=m,seed=x['seed'],meta=dict(arm='E',s=None,task=x['task'],item='q9 text '+g));assert p+m==END+1 and p<=896
    assert len(set(o))==32;L=[old[h] for h in sorted(old)]
    for s in(0,1): put(SP+f'r104_{s}.json',dict(plan='HX1017',rows=L[16*s:16*s+16]))
    print('texts: 32 of',END+1,'tokens; kept',len(keep),'prompts of the 4B, replaced',{h:g for h,g in zip(sorted(old),o) if h!=g},'; tasks',{t:sum(r['meta']['task']==t for r in L) for t in('math','struct')})
def seed():
    a,b=(open(f,'rb').read() for f in(A4+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json',R+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json'));assert a==b,'another tokenizer'
    for n in('q179t68A','q179t68B','q179t68C','q179t68Xz','q179b60N0','s179n'): same(SP4+n+'.json',SP+n+'.json')
    assert all(r['meta']['tab']==[] for r in J(SP+'q179t68Xz.json')['rows']) and set(json.load(open(H+'/wid212.json'))['G79b70'])=={8};print('seed: specs without prices in place; tokenizer the same file')
class Costs:
    """np.load answers the 4B's gradient cost table (calib152.npz) with the 9B's; everything else as it is"""
    def __enter__(s):
        s.o=np.load;s.n=0;z=s.o(Q+'calib/calib.npz');assert z['cost'].shape==(768,7) and z['widths'].tolist()==[2,3,4,6,8,16,32]
        def f(p,*a,**k):
            if str(p).endswith('calib152.npz'): s.n+=1;return z
            return s.o(p,*a,**k)
        np.load=f;return s
    def __exit__(s,*a): np.load=s.o
def split(M,p):
    """mk295gf.py's rule: widest KV that holds p + 7,424 tokens beside an all-2-bit state, GGA + PW on the bytes left; none holds them: KV 2 and state 2 bit = the split that reaches farthest (sched179.static)"""
    import sched179 as S,mk179 as K9
    BL={4:1114112,3:851968,2:589824};q=(p+7424)//128;room=lambda b:M-S.WIN-q*BL[b];lo=96+768*K9.c(2);ok=[b for b in BL if room(b)>=lo]
    return (max(ok),np.asarray(S.gga(room(max(ok))))) if ok else (2,np.full(768,2))
def caps():
    import mk179 as K9
    p=len(J(SP+'q179t68Xz.json')['rows'][0]['prompt_ids']);full=K9.UB+K9.WIN+((p+7031)//128)*K9.kvb(1,[4]*64);return p,dict(H=int(.5*full),K=int(.6*full))      # mk269b.py's line
def plans():
    import mk214 as G2;W={};by=G2.by
    with Costs() as c:
        for a,B in G2.ARM.items(): w,x,b=G2.plan(B);W[f'G79g{B}']=w.tolist();print(f'G79g{B}: sum of bits {w.sum()} of {768*B},',{int(v):int((w==v).sum()) for v in np.unique(w)},f'{by(w):,} B; cost {x:.5f}, bound {b:.5f}')
        n1=c.n;assert n1==3;p,M=caps()
        for t,m in M.items(): kv,w=split(m,p);W[f'G79t{dict(H=50,K=60)[t]}']=w.tolist();print(f'G at cap {t}: KV {kv} bit, state mean {w.mean():.2f},',{int(v):int((w==v).sum()) for v in np.unique(w)},f'{by(w):,} B of a cap of {m:,}')
        import sched179 as S;W['G79a60']=np.asarray(S.gga(J(SP4+'s179f.json')['pb'])).tolist()      # smoke of G at the 4B smoke's own state bytes
        assert c.n>n1,'the split did not read the cost table'
    put(R+'E-0194/wid9b.json',W);put(R+'E-0194/wid214.json',{k:v for k,v in W.items() if k[:4]=='G79g'})
    o=json.load(open(H+'/wid214.json'));print('heads with the 4B\'s width:',{k:int((np.array(W[k])==np.array(o[k])).sum()) for k in o})
def const():
    import mk185,mk187;Wd=np.array(json.load(open(H+'/wid161.json'))['A2']).reshape(24,32);U={}
    for w in(8,6,4,3,2):
        same(Q+f'coef/U{w}u.none_cmp.npz',CO+f'U{w}u_cmp.npz');z=np.load(CO+f'U{w}u_cmp.npz');assert str(z['plan'])==f'U{w}' and not z['ah'].any() and (float(z['kap']),float(z['tau']))==(.5,.05);U[w]=z;same(Q+f'law/U{w}.u.law.none.jsonl.gain.npz',R+f'E-0194/law/U{w}u.jsonl.gain.npz');x=np.load(Q+f'law/U{w}.u.law.none.jsonl.loss.npy');assert not x.any()
    f=CO+'A2_cmp.npz'
    if not os.path.exists(f): np.savez(f,**{k:sum(np.where(Wd==w,U[w][k],0) for w in U) for k in('ah','bh','ch')},kap=.5,tau=.05,plan='A2')      # the A2 store holds no head in arm X; the driver wants it loaded
    f=CO+'RES16.npz'
    if not os.path.exists(f): np.savez(f,mem=np.full((24,32),np.nan))      # price102.const copies 'mem', the prices never read it
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): mk185.const();mk187.const()      # they print the largest constants
    print('const: U8z U6z U4z U3z U2z A2 and five law files in place')
def prices():
    F=R+'E-0191/out/f/';fs=sorted((f for f in glob.glob(F+'p179h_k1_*-*.npz') if '.tmp' not in f),key=lambda f:int(f.rsplit('_',1)[1].split('-')[0]));Z=[np.load(f) for f in fs];g=lambda k:np.concatenate([z[k] for z in Z]);rid=g('rids').tolist();assert len(set(rid))==len(rid)==32,(len(rid),'texts priced');want=sorted(r['rid'] for s in(0,1) for r in J(SP+f'r104_{s}.json')['rows']);assert sorted(rid)==want
    assert all(int(z['kvsign'])==1 and int(z['kref'])==4 and z['s'].tolist()==[1152,4224,6144] and int(z['hor'])==2048 for z in Z)
    for i,p in enumerate(('0-8','8-16','16-24','24-32')): np.savez(F+f'p164h_s0_{p}.npz',rids=rid[8*i:8*i+8],s=Z[0]['s'],**{k:g(k)[8*i:8*i+8] for k in('st_I','st_S1')})
    print('prices: 32 texts, state and KV of one run')
def load():
    import sched179 as S;S.O=R+'E-0191/out/f/';x,_=S.load(S.O+'p179h_k1');return S,*S.prices(x,np.arange(32)),S.menu(H+'/cells_all.npz',[])
def specs():
    import mk179 as K9,mk214 as G2,ledger214 as L,verify179 as V;assert K9.SP==L.SP==SP.rstrip('/');S,st,kv,m=load();r=lambda d:json.loads(json.dumps(d))
    if not os.path.exists(SP+'q179t69NK.json'): runpy.run_path(H+'/mk269b.py',run_name='mk9b')
    G2.SP=SP;G2.HERE=R+'E-0194'
    if not os.path.exists(SP+'q179t69IK.json'): runpy.run_path(H+'/mk269c.py',run_name='mk9b')
    W=J(R+'E-0194/wid9b.json');p,M=caps()
    for t in 'HK':
        with Costs(): kb,w=split(M[t],p)
        P=f'G79t{dict(H=50,K=60)[t]}';assert w.tolist()==W[P];d=J(SP+'q179t68C.json');d.update(plan=P,pb=G2.by(w));X=J(SP+f'q179t69X{t}.json')['rows']
        for a,y in zip(d['rows'],X): assert a['prompt_ids']==y['prompt_ids'] and a['seed']==y['seed'] and y['meta']['M']==M[t];q=a['meta'];a['rid']=a['rid'].rsplit('_',1)[0]+'_79t69G'+t;q.update(arm='d79t69G'+t,label='step269',M=M[t],kvw=kb,plan=P,state=G2.by(w))
        put(SP+f'q179t69G{t}.json',d);print('G'+t,'KV',kb,'state mean %.2f'%w.mean(),'holds',max(K9.walk(d['rows'][0],p+12288))-p,'new tokens')
    y=J(SP4+'s179y.json');y['cells']='cells_all.npz'      # smoke of X: the 4B's 16 texts and small caps, the 9B's queue
    for a in y['rows']: n=len(a['prompt_ids']);e,_=S.solve('Q',a['meta']['M'],n,a['n_end'],st,kv,m,0);t=r(S.table(e,'Q'));V.walk(r(t),n,n+a['n_end'],a['meta']['M'],every=False);a['meta']['tab']=t
    assert any(v for a in y['rows'] for _,v in a['meta']['tab']);put(SP+'s179y.json',y);put(SP+'s179a.json',G2.arm('s179n','A',np.array(W['G79g4'])));y=J(SP4+'s179f.json');b=G2.by(np.array(W['G79a60']));assert b<=y['pb'];y['pb']=b;[a['meta'].update(state=b) for a in y['rows']];put(SP+'s179f.json',y);print('smokes s179y s179n s179a s179f')
def check():
    """by hand: head = 128 columns x 128 rows x w bit + scales (128 FP16 + 128 FP16, at 2 bit 512 + 128) + queue 8 (K 128 + V 128 bytes FP8, 8 scales of 1 value FP16 x 2 = 264); KV block of 128 tokens of a head = 128 x 256 x w bit + 256 groups x 2 x FP16"""
    import ledger214 as L,verify179 as V
    hb=lambda w:128*128*w//8+(2*(512+128) if w==2 else 2*(128+128))-(0 if w==2 else 0)+8*264;kb=lambda w:128*256*w//8+256*2*2;import mk179 as K9
    assert all(hb(w)==K9.c(w) for w in(2,3,4,6,8)),[(w,hb(w),K9.c(w)) for w in(2,3,4,6,8)];assert {w:kb(w) for w in(4,3,2)}==K9.KV and 96+768*hb(8)==K9.UB==14598240 and 32*kb(2)*2//8==K9.PQ[2]
    W=J(R+'E-0194/wid9b.json');n=0
    for a in 'XNAHIG':
        for t in 'HK':
            f=f'q179t69{a}{t}.json';d,o=J(SP+f),J(SP4+f) if a!='G' else J(SP4+'q179t68C.json');hd={k for k in set(d)|set(o) if k!='rows' and d.get(k)!=o.get(k)};assert hd<=dict(X=set(),N=set(),G={'plan','pb'}).get(a,{'pb','ledger_state','real'}),(f,hd);assert len(d['rows'])==100
            sb=None if a=='X' else K9.UB if a=='N' else 96+sum(hb(w) for w in W[d['plan']]);c={}
            for r,q in zip(d['rows'],o['rows']):
                m,k=r['meta'],q['meta'];assert (r['prompt_ids'],r['seed'],r['n_end'],r['sched'])==(q['prompt_ids'],q['seed'],q['n_end'],q['sched']) and m['res']=='NONE' and 'x' not in m;assert a=='G' or r['rid']==q['rid'] and m['M']==k['M'];e={x for x in set(m)|set(k) if m.get(x)!=k.get(x)};assert e<={'X':{'tab'},'N':set(),'G':{'arm','label','M','kvw','plan','state'}}.get(a,{'state','pmk'}),(f,e)
                if a in 'AHIG': assert m['state']==d['pb']==sb
                key=json.dumps([len(r['prompt_ids']),m['M'],m.get('tab'),m.get('pmk')])
                if key in c: continue
                p=len(r['prompt_ids']);g=V.walk(json.loads(json.dumps(m['tab'])),p,p+r['n_end'],m['M'],False) if a=='X' else L.walk(r,p+r['n_end']);c[key]=max(g)-p;assert max(v[0] for v in g.values())<=m['M'];n+=len(g)
                for i,v in g.items():      # the bytes written down again
                    if a=='X': s,u=v[1],v[2]
                    elif a=='G': s,u=sb,[64*(m['kvw']==w) for w in(4,3,2)]
                    else: w0=v[1][0];s,u=sb+32768,[64*(w0==w) for w in(4,3,2)]
                    assert v[0]==s+4194304+i//128*sum(x*kb(w) for x,w in zip(u,(4,3,2))),(f,i)
            print(f[:-5],'100 rows = the 4B\'s but',sorted(hd|{'tab'} if a=='X' else hd),'; holds',sorted(set(c.values())),'new tokens')
    print('check:',n,'row-tokens by hand formula, never over the cap: PASS')
if __name__=='__main__': [globals()[w]() for w in sys.argv[1:]]
