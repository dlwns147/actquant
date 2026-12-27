"""cpu157.py: CPU test of joint157.py on specs/c157.json = cpu139u.run as cpu144.py takes it (stubs: model, prefill, layer step, attention kernel, br185's loop; real: Row, ledger, install, both arenas, 4 > 3 > 2 bit, signed code of arm S, both state stores, conversions of all 24 layers, checks, finish) + tap157.py on stub logits.
The stub's logits are one random vector a step for all rows, bent by what the row stores before the step (which store is active, blocks at 3 / 2 bit): so R = R2 exactly, and every schedule must leave R at the position of its first other bit. ph, the prompt attention of arm S and the reference drivers are NOT covered
  cpu157.py dry DRIVER SPEC: a driver as joint157.py --as takes it (- = joint157.py itself), read and run up to the first call of the engine: its own checks of spec and plans, its install and tap157's"""
import os,sys,json,shutil,torch,mk157 as MK
def go(Mo):
    torch.set_grad_enabled(False);s=open(os.path.join(Mo.D0,'cpu139u.py')).read();rows=Mo.SPEC['rows'];JT=repr(Mo.JT);nc=sum(MK.events(MK.sim(MK.arm(x),len(x['prompt_ids']),len(x['prompt_ids'])+x['n_end']-1,x['meta']['M']))['state']>0 for x in rows if MK.arm(x) not in MK.SEC)
    def rep(a,b,n=1):
        nonlocal s;assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
    rep("x['meta']['j']=='LzU'","x['meta']['j'] in "+JT,3);rep("import mk139u as MK,","import mk157 as MK,");rep("MK.checkq(q,","MK.ledgers(q,");rep("W.converted==3",f"W.converted=={nc}")
    rep("ss.pre_codes=memo[two,e]","ss.pre_codes=memo[two,e];return None,torch.randn(1,50,generator=torch.Generator().manual_seed(5))+.3*two*torch.arange(50)/50")
    rep("EF._pack_rows(s,sl_);return torch.zeros(N,50)","c3,c2=(torch.tensor([float(Mo.J.led[r].b.count(w)) for r in range(N)]) for w in(3,2));sig=.3*(W.d[0]['mode']>=2).float()+.05*c3+.11*c2;EF._pack_rows(s,sl_);return torch.randn(1,50,generator=g)+sig[:,None]*torch.arange(50)/50")
    for a,b in(('col(r,n+k)','col(0,n+k)'),('col(r+5,n+k)','col(5,n+k)'),('col(r+o,n+k)','col(o,n+k)'),("torch.randint(0,100,D[n][r].shape,generator=g)","torch.randint(0,100,D[n][r].shape,generator=torch.Generator().manual_seed(9))")): rep(a,b)      # one text: the same keys, values and queue in every row
    import tap157;b0=tap157.install
    def install(g,rows):      # token ids of the texts do not fit the stub's 50 words
        b0(g,rows);bd=g['EI'].build
        def build(*a,**k): o=bd(*a,**k);tap157.T.ids%=50;return o
        g['EI'].build=build
    tap157.install=install;ns=dict(__name__='cpu139u',__file__=os.path.join(Mo.D0,'cpu139u.py'));exec(compile(s,'cpu139u.py','exec'),ns);ns['fits']();Mo.CHK=os.environ.get('J115_CHK')=='1';Mo.EI.attend_arena_i=lambda *a:None;Mo.kcheck=lambda *a:None      # the kernels are stubs
    import numpy as np;ns['run'](Mo,rows,signed=True);o=sys.argv[sys.argv.index('--out')+1];z=np.load(o+'.r157.npz');W=MK.curves(z,Mo.SPEC);print('[cpu] KL and first choice: R2 = R exactly; schedules leave R at position',W,'as the formulas say')
    c=z['crc'];a=z['arms'].tolist();i={k:a.index(k) for k in a};n=c.shape[1]-1;same=lambda u,v,k:[b for b in range(1,14) if c[i[u],b,k]==c[i[v],b,k]];p=len(rows[0]['prompt_ids']);S={k:MK.events(MK.sim(k,p,p+rows[0]['n_end']-1,rows[0]['meta']['M'])) for k in MK.ARM}
    assert (c[i['R'],1:14]==c[i['R2'],1:14]).all() and c[i['R'],1:14].all();assert same('JC','R',0)==list(range(1,14)) and same('JC','K',1)==list(range(1,14))==same('JI','JK',1) and not same('S','R',1) and not same('K','R',0)
    for k in('JK','JL','JI','JS'): b=MK.blk(S[k]['state']);assert same(k,'R',0)==list(range(1,b)),(k,b,same(k,'R',0))
    for k in('JK','JL','JI','JS','JC','K'): b=MK.blk(S[k]['kv3']);assert same(k,'R',1)==list(range(1,b)),(k,b,same(k,'R',1))
    print('[cpu] stored codes: R2 = R; JC state = R, KV = K; JI KV = JK; every schedule = R up to its own first lowering, state and KV each; ALL PASS')
def dry(n,q):
    import joint157 as J,tap157;d=json.load(open('/SSD/actquant_rloop/E-0191/specs/'+q+'.json'));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp'],E168_PLAN='/SSD/actquant_rloop/'+dict(U8='E-0194/U8.pt',HX1017='E-0183/plans/HX1017.pt')[d['plan']])
    if 'plan2' not in d: [os.environ.pop(k,None) for k in('E194_PLANB','E194_CMPB')]
    sys.argv=['joint157.py','--spec',f'/SSD/actquant_rloop/E-0191/specs/{q}.json','--out','/tmp/dry'];t,F=J.text() if n=='-' else J.driver(n);g=dict(__name__='joint157',__file__=F);exec(compile(t,n,'exec'),g);g=g.get('G157') or g;tap157.wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm;b=g['EI'].build
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: assert g['EI'].build is not b and tap157.T.rows==d['rows'] and all(k in g for k in('oget','R','J')) and hasattr(g['R'].SWM.W,'d');print('[cpu dry]',n,q,len(d['rows']),'rows: checks of the driver, its install and the records\' PASS',flush=True)
if __name__=='__main__' and sys.argv[1]=='dry': dry(*sys.argv[2:])
