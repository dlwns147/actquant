"""test179.py (container, CPU): tests of win179.py + joint179 / joint179p / joint179s + refill179.py
  [all | ARM ..]   per ARM (j = our tables, p = PM-KVQ on the 8-bit state, s = GGA + PW static, u = 2611.38968's cell): run a = 3 slots with refill; b = as many slots as rows; d = a with KVSIGN 1; c = as a, killed in the middle and started again (RF_SAVE); a = b = c in tokens, step records, bytes, crc of all codes after every block; bytes and widths against mk179.py's closed formula; ends by full memory. Arms j and p together: one text with the same width history, stored values bit for bit
  one ARM SPEC OUT    one run. J115_CHK=1. Real: the drivers' texts, refill loop, sampling, ledgers, prompt codes and join, V tokens one by one, blocks, lowerings, both state stores, all checks. Stub (cpu162c.py's): model, prompt pass, layer steps, attention kernels (torch twins of the driver); K, V of a token depend on row and position alone
                In a run every token of the looked rows is held against ref179.py; here, at n = 1 127 128 129 255 256 257 300 640: which tokens are exact and which coded, for K and V, and attention of the driver's functions against a dense softmax. After it: the prompt's attention against a plain token by token one; codes against the user's rotated fake_quant; one width down against the integer codes
  dry SPEC      a real spec up to the first call of the engine
NOT covered: Triton kernels, captured graph, real prompt pass, memory: run179s.sh"""
import os,sys,json,subprocess,random,shutil,glob
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F0=os.path.join(HERE,'cpu162c.py');_s=open(F0).read();W=os.environ.get('T179_DIR','/tmp/test179')
def _r(a,b):
    global _s
    assert _s.count(a)==1,(_s.count(a),a);_s=_s.replace(a,b)
_r("PT=dict(","PT=dict(DB7=A+'/E-0189/plans/DB7.pt',")
_r("base=types.SimpleNamespace(plan=pl,_pd={},group=32)","base=types.SimpleNamespace(plan=pl,_pd={},group=32,quantize=lambda S,l:S)")
_r("    def pf(ids):\n","    def pf(ids):\n        if hasattr(J,'pl') and J.pr is not None: J.pl[J.pr]=1.\n")
_r("                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1\n","                C.BUF.setdefault('Y',z(N,32,128,128))\n                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1\n")
_r("assert torch.equal(x.half().float(),x),'the step reads more than FP16'","assert 'uni_round' in g and g['levels'](x)<=2**g['UN']['b'],'the step reads more than the levels'")
_r("d170.TT.add_(1);lg=[]","d170.TT.add_(1) if d170.DM else None;lg=[]")
_r("f=lambda o,k,a,b:torch.stack([col(x,o+n+k) for n in range(a,b)],1)","f=lambda o,k,a,b:torch.stack([col(x,o+n+k) for n in range(a,b)],1) if b>a else noise[:,:0]")      # a prompt that ends with a block leaves nothing exact but V's 128
_n=__name__;__name__='cpu162c_part';exec(compile(_s,F0,'exec'),globals());__name__=_n
import mk179 as K
AT=(1,127,128,129,255,256,257,300,640);DR=dict(j='joint179',p='joint179p',s='joint179s',u='joint179u')
def env(S): os.environ.update(J115_CHK='1',E170_DM='1',E190_LAM='32',E190_EPS='0.2',E191_CMP=S['plan']+'_u2' if S['cmp']=='NONE' else S['cmp'],E168_PLAN=PT[S['plan']],E194_COPY='0',W179_ROWS='3'); 'plan2' in S and os.environ.update(E194_PLANB=PT[S['plan2']],E194_CMPB=S['cmp2'])
def load(S):
    import refill179 as M;d=S['driver'];M.RF.driver=d;M.plan(S);t,F=M.text(d);g=vars(M);g.update(__name__='refill179_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g);return M,g
def spec3(a):
    """12 rows: a prompt of every length of AT, lowerings at blocks' ends and at the prompt's end with an unfinished V block, two rows whose memory gets full"""
    r=random.Random(179);R=[];P=[1,300,127,640,128,257,129,300,255,256,1,129]
    for i,p in enumerate(P):
        end=680 if p<600 else 780;full=i in(7,10);x=dict(rid=f'r{i}_{a}',group=f'g{i}',prompt_ids=[r.randrange(40) for _ in range(p)] if i!=10 else [39],hist=[],kind='Q',t_b=0,actions=[],sched=[[1,['rsr']]],after='free',seed=100+i,n_end=end-p,klref=None);m=dict(arm=a,end=1<<30 if i!=8 else 333,M=1<<40);x['meta']=m
        if a=='j':
            u=[4]*64;H=list(range(768));r.shuffle(H);T=[];m.update(j='Tab',res='A2F',gate=1)
            for n in ([p] if i in(1,5,6,7,11) else [])+[n for n in range(256,end+1,128) if n>p]:
                e=dict(l=[]);n==p and i==1 and [e['l'].append(['V',l,h,w]) or u.__setitem__(32+4*l+h,w) for l in(0,7) for h,w in((0,3),(1,3),(1,2))]
                for z in r.sample(range(64),12):
                    if u[z]>2: w=r.choice((2,3)) if u[z]>3 else 2;e['l'].append(['KV'[z//32],z%32//4,z%4,w]);u[z]=w
                (i%3==0 and n%256==0) and e.update(s=[H[:90]]) or None;H=H[90:];T.append([n,e])
            m['tab']=[t for t in T if not full or t[0]<=384]
            if i==11: m['tab']=T=[[384,dict(l=[['KV'[z//32],z%32//4,z%4,3] for z in range(64)])],[512,dict(l=[['KV'[z//32],z%32//4,z%4,2] for z in range(64)])]]      # the history arm p has with 5 blocks
            if full: m['M']=1<<40;f=K.walk(x,end);m['M']=f[511][0]+1000
        elif a=='p': q=p//128;nb=(3 if q<2 else 5) if full else 5 if i==11 else max(end//128,-(-q*K.PQ[4]//K.PQ[2]));m.update(j='PMK',pmk=dict(fin=[2]*8,nb=nb),M=K.UB+K.WIN+K.T1+8*nb*K.PQ[2])
        else:
            w=(2,2,3,2,2,4,2,2,2,2,2,2)[i];m.update(j='SPs',kvw=w,res='NONE',gate=1)
            if a=='u': x['sched']=[[1,['exact']]];m.update(kvw=2,x=1,state=K.US(8))
            if full: m['M']=K.walk(x,end)[511][0]+1000
        if i==11: x['rid']='r11_twin'
        R.append(x)
    assert len({tuple(x['prompt_ids']) for x in R})==12;return dict(K.HEAD[a],rows=R)
SEEN={}
TW={}
def hook(sl,r,n,l,i,role,a,R):
    if R.x['rid']=='r11_twin': TW[n,l,role]=a.clone()
    g=G[0];S9=g['W9'];x=R.x;kc=128*(n//128);vc=max(0,n-128);d=kc if role=='K' else vc;pm=x['meta']['j']=='PMK';c=R.c.sum(1).tolist();o=int(pm and d>0);assert c==[d-o]*4 and bool(R.c[:,o:d].all()) and not bool(R.c[:,d:].any()),(x['rid'],n,role,c,d)
    same_=(a==R.E[:,:n]).all(2);assert bool(same_[:,d:].all()) and not bool(same_[:,o:d].all(1).any()) if d>o else bool(same_.all()),(x['rid'],n,role,'exact tokens')
    if n in AT: SEEN.setdefault(n,{}).setdefault(role,set()).add((d-o,n-d+o));SEEN[n].setdefault('rows',set()).add(('prompt ' if n-1==len(x['prompt_ids']) else 'decode ')+x['rid']);l==7 and role=='V' and g['kcheck'](g['T'].eng,sl)
G=[None]
def after(g,a):
    """prompt attention and codes, outside a run"""
    import torch;S9=g['W9'];J=g['J'];gen=torch.Generator().manual_seed(5);H,D=4,256;Q0=g['EF'].HP.hadamard(D,'cpu').float();rel=g['rel'];import ref179;bad=0;import types,torch.nn.functional as F
    f=S9.sdpa(lambda *a,**k:(_ for _ in()).throw(AssertionError('old path')));ck=dict(g['chunk169'].CK);g['chunk169'].CK['on']=128;ws=(2,3,4) if a=='s' else (2,) if a=='u' else (4,);worst=0.;i3=g['T'].eng.att[3];one=torch.ones(D)
    for T in AT[1:]:
        for w,sg in [(w,sg) for w in ws for sg in(0,1)]:
            x=json.loads(json.dumps(J.rows[0]));x['prompt_ids']=[1]*T;x['meta'].pop('tab',None);a not in 'su' or x['meta'].update(kvw=w);x['meta'].setdefault('tab',[]);a!='p' or x['meta']['pmk'].update(nb=99);old=J.rows;J.rows=[x];z=lambda h,s:(torch.randn(1,h,T,D,generator=gen)*s).to(torch.bfloat16);q,k,v=z(16,2),z(H,2),z(H,1);S9.S.pr=0;S9.S.sign=sg;S9.S.DK,S9.S.DV=([torch.ones(1,D) for _ in range(8)] for _ in 'KV') if sg else (None,None);S9.setsign(0);dk,dv=(S9.pattern(x['group'],3,o_) if sg else one for o_ in 'KV');out,_=f(types.SimpleNamespace(layer_idx=g['T'].eng.att[3]),q,k,v,None,scaling=D**-.5)
            rot=lambda y,d:((y.float()*d)@Q0).to(y.dtype);back=lambda y,d:((y.float()@Q0.T)*d).to(torch.bfloat16);want=torch.zeros(16,T,D)
            for s in range(0,T,128):      # what is stored at n = s, from the reference, then every query alone
                e=min(T,s+128);kk,vv=k[0,:,:e].clone(),v[0,:,:e].clone()
                for role,y,d_ in(('K',kk,dk),('V',vv,dv)):
                    if s: x['prompt_ids']=[1]*s;Rf=ref179.Ref(g,x,3,g['T'].eng.att[3],role,rot((k if role=='K' else v)[0,:,:s],d_));y[:,:s]=torch.where(Rf.c[...,None],back(Rf.V,d_),y[:,:s])
                for t in range(s,e): want[:,t]=(torch.softmax((q[0,:,t].float().view(H,4,D)@kk[:,:t+1].float().transpose(1,2))*D**-.5,-1)@vv[:,:t+1].float()).reshape(16,D)
            er=float(rel(out[0].transpose(0,1).float(),want));worst=max(worst,er);bad+=er>.02;J.rows=old;S9.S.pr=None;S9.S.sg=0;S9.S.sign=0;S9.S.DK=S9.S.DV=None
    g['chunk169'].CK.clear();g['chunk169'].CK.update(ck);print(f"[test179] {a}: prompt attention at T = {AT[1:]}, KV {ws} bit, KVSIGN 0 and 1 = every query alone over what the reference holds: largest relative error {worst:.1e}",'FAIL' if bad else 'PASS',flush=True)
    o=[]
    for n in AT:      # what lies in a slot right after the prompt, before any step
        for w in ws:
            x=json.loads(json.dumps(J.rows[0]));x['prompt_ids']=[1]*n;x['meta'].update(tab=[]) if a not in 'su' else x['meta'].update(kvw=w);a!='p' or x['meta']['pmk'].update(nb=99);old=J.rows;J.rows=[x];i=g['T'].eng.att[3];t=128*(n//128);c=[]
            for role in 'KV':
                E=(torch.randn(H,n,D,generator=gen)*2).to(torch.bfloat16);t and S9.join(i,0,role,E[:,:t],n,x['meta']['j'],False);R=ref179.Ref(g,x,3,i,role,E);a_=torch.cat([g['oget'](i,0,role,0,t//128),E[:,t:]],1);ok=torch.equal(a_,R.V) and bool((a_==E).all(2)[~R.c].all());bad+=not ok;c.append(f"{role} {int(R.c[0].sum())} / {n-int(R.c[0].sum())}{'' if ok else ' FAIL'}")
            J.rows=old
        o.append(f'n {n}: '+', '.join(c))
    print(f"[test179] {a}: a slot right after a prompt of n tokens = the reference, coded / exact: "+'; '.join(o),'FAIL' if bad else 'PASS',flush=True)
    import ast,math;S_='/SSD/actquant_rloop/work/search_tf5/';ns=dict(torch=torch,math=math,_STATE=dict(H={}));C_=S9.code;src=lambda f,k:next(ast.get_source_segment(open(f).read(),n) for n in ast.parse(open(f).read()).body if getattr(n,'name','')==k)
    exec(src(S_+'quant/kivi_utils/new_pack.py','fake_quant'),ns);exec(src(S_+'model/kv_rotation.py','hadamard'),ns);exec(src(S_+'model/kv_rotation.py','_rotated_fake_quant').replace('_rotates(along)','True').replace('_plain_here(along)','False').replace("basis(","hadamard("),ns);ns['_STATE']['orig']=ns['fake_quant'];ref_=ns['_rotated_fake_quant'];BF=torch.bfloat16
    X=(torch.randn(H,512,D,generator=gen)*torch.randn(H,1,D,generator=gen).exp()).to(BF);q2=lambda y:float((y.float()-X.float()).square().sum()/X.float().square().sum());fq=ns['fake_quant']
    # same stored input (rotated once, in BF16, as the engine keeps it): codes may differ only at a tie (the user's step has + 1e-7), values by one BF16 rounding. Then the whole path: the user's rotates in FP32 at every call, ours stores the rotated value in BF16
    for sg in(0,1):
        o=[]
        for role,al in(('K','channel'),('V','token')):
            d_=S9.pattern('g0',3,role) if sg else torch.ones(D);rot=((X.float()*d_)@Q0).to(BF);fl=lambda y:(y.transpose(1,2) if role=='K' else y).float().reshape(H,-1,128)
            for w in(4,3,2):
                Y=C_(rot,role,w);t,u,v=fl(rot),fl(Y),fl(fq(rot[None].float(),128,w,al)[0]);lo=t.amin(-1,keepdim=True);d=(t.amax(-1,keepdim=True)-lo)/(2**w-1);cu,cv=((s_-lo).div(d).round() for s_ in(u,v));df=cu!=cv;tie=((t-lo)/d%1-.5).abs();far=float(tie[df].max()) if df.any() else 0.;ve=float(((u-v).abs()/v.abs().clamp_min(1e-6))[~df].max())
                y=(Y.float()@Q0.T)*d_;z=ref_((X.float()*d_)[None],128,w,al)[0]*d_;z16=(ref_((X*d_.to(BF))[None],128,w,al)[0]*d_.to(BF)).float();ok=far<1e-4 and ve<=2**-8 and abs(q2(y)/q2(z)-1)<.01;bad+=not ok;o.append(f"{role} {w} bit: codes that differ {float(df.float().mean()):.1e} (all ties, at most {far:.0e} of a step off .5), others' values within {ve:.1e} (BF16 half step 3.9e-03); whole path: squared error against exact {q2(y):.5f}, the user's in FP32 {q2(z):.5f}, in BF16 {q2(z16):.5f}{'' if ok else ' FAIL'}")
        print(f"[test179] {a}: fresh code, KVSIGN {sg}, against the user's {'x D H, fake_quant, back' if sg else 'rotated fake_quant'}: "+'; '.join(o),'FAIL' if bad else 'PASS',flush=True)
    rot=(X.float()@Q0).to(BF);o=[]
    for role in 'KV':
        for w in(3,2):      # the same step from integer codes and BF16 ends alone
            L=2**(w+1)-1;P=C_(rot,role,w+1);t=(rot.transpose(1,2) if role=='K' else rot).float().reshape(H,-1,128);lo,hi=t.amin(-1,keepdim=True),t.amax(-1,keepdim=True);c=((t-lo)/((hi-lo)/L).clamp_min(1e-10)).round().clamp(0,L).int();m=(((c>>1)*2+.5)*((hi-lo)/L)+lo).to(BF);m=m.reshape(H,D,-1).transpose(1,2) if role=='K' else m.reshape(H,-1,D);ok=torch.equal(C_(m.contiguous(),role,w),S9.lowered(P,role,w));bad+=not ok;o.append(f'{role} {w+1} > {w} {ok}')
    print(f"[test179] {a}: one width down = the same step on the stored integer codes and ends, no exact value: {', '.join(o)}",'FAIL' if bad else 'PASS',flush=True);o=[];X=rot[:,:128].contiguous()
    for w in(4,3,2): Y=C_(X,'V',w);ok=all(torch.equal(C_(X[:,t:t+1],'V',w),Y[:,t:t+1]) for t in range(128));bad+=not ok;o.append(f'{w} bit {ok}')
    for w in(3,2): M4=C_(X,'V',w+1);Y=S9.lowered(M4,'V',w);ok=all(torch.equal(S9.lowered(M4[:,t:t+1],'V',w),Y[:,t:t+1]) for t in range(128));bad+=not ok;o.append(f'{w+1} > {w} {ok}')
    print(f"[test179] {a}: a V token coded alone = coded in its block, bit for bit: {', '.join(o)}",'FAIL' if bad else 'PASS',flush=True);return bad+signs(g,a)
def signs(g,a):
    """KVSIGN through the engine's own places: prompt -> flip -> rotate -> arena and ring; ArenaLayer.update; EngineI.attend; exact KV, 3 slots, then slot 1 used by another question"""
    import torch,types;S9=g['W9'];S=S9.S;J,P,EI,EF,rel=(g[k] for k in('J','P','EI','EF','rel'));HP=EF.HP;BF=torch.bfloat16;N,H,D=EF.MF,4,256;att=S.eng.att;i=att[3];gen=torch.Generator().manual_seed(9);z=lambda *s:(torch.randn(*s,generator=gen)*2).to(BF);u0=P.ArenaLayer.update;S.sign=0;S9.signs_on(S.eng,N);bad=int(S.DK is not None or P.ArenaLayer.update is not (S.U0 or u0));old=J.rows,J.a2.clone(),J.dr.clone(),g['CPUT'],S.eng;R={};T_=[300,129,40];Kx,Vx=([{l:z(1,H,n,D) for l in att} for n in T_+[257]] for _ in 'KV');nk,nv_=z(4,H,1,D),z(4,H,1,D);q=z(4,16,1,D);J.dr.zero_()
    e0=types.SimpleNamespace(probe={l:dict(kind='static',bk=3,bv=3) for l in att},nkv=H,hd=D,dev='cpu',capture=None)
    for sg in(0,1):
        S.sign=sg;J.rows=[dict(group=f'q{k}') for k in range(N)];Ly=P.ArenaLayer(e0,i,1024);e=types.SimpleNamespace(att=att,dev='cpu',prefill=lambda c:(c,));e.attend=a0=types.MethodType(EI.EngineI.attend,e);p0=e.prefill;S9.signs_on(e,N);S.eng=e;(bad:=bad+(not sg and (e.attend is not a0 or e.prefill is not p0)));n=T_[:];src=[0,1,2];W=torch.zeros(N,dtype=torch.long)
        def fill(r,k):
            S.pr=r;g['CPUT']=False;c1=types.SimpleNamespace(layers={l:types.SimpleNamespace(keys=Kx[k][l].clone(),values=Vx[k][l].clone()) for l in att})
            try: e.prefill(c1)
            finally: g['CPUT']=old[3];S.pr=None
            m=n[r];t=128*(m//128);A=HP.rot(c1.layers[i].keys[0]),HP.rot(c1.layers[i].values[0]);p=torch.arange(t,m)%256
            for role,x,w in zip('KV',A,(Ly.wk,Ly.wv)): t and g['oput'](i,r,role,0,x[:,:t]);w[r][:,p]=x[:,t:]
            J.a2[r]=W[r]=t
        def ask():
            Ly.lens=torch.tensor(n);ks=torch.stack([nk[k] for k in src]);vs=torch.stack([nv_[k] for k in src]);qs=torch.stack([q[k] for k in src]);e._cur_slice=types.SimpleNamespace(cache=types.SimpleNamespace(layers={i:Ly}),meta_d={3:torch.tensor([[3,3,1024]]*N,dtype=torch.int32)},nsp=J.arg[i][1]);e._cur_done=W.clone();e._cur_lens=Ly.lens;Ly.update(ks,vs);o=e.attend(types.SimpleNamespace(layer_idx=i),qs,ks,vs,D**-.5)[:,0].float();d=torch.stack([(torch.softmax(qs[r,:,0].float().view(H,4,D)@torch.cat([Kx[k][i][0],nk[k]],1).float().transpose(1,2)*D**-.5,-1)@torch.cat([Vx[k][i][0],nv_[k]],1).float()).reshape(16,D) for r,k in enumerate(src)]);return o,d
        [fill(r,r) for r in range(3)];A=ask();src[1]=3;n[1]=257;J.rows[1]=dict(group='q3');fill(1,3);B=ask();R[sg]=(A,B)
    S.sign=0;S9.signs_on(old[4],N);J.rows,J.a2[:],J.dr[:],S.eng=old[0],old[1],old[2],old[4];d=[float(rel(R[1][k][0],R[0][k][0])) for k in(0,1)];ed=[float(rel(R[s][k][0],R[s][k][1])) for s in(0,1) for k in(0,1)];one=S9.pattern('q1',3,'K');two=len({tuple(S9.pattern(x,l,r).tolist()) for x in('q1','q3') for l in range(8) for r in 'KV'});bad+=max(d+ed)>.01 or two!=32 or P.ArenaLayer.update is not S.U0 and S.U0 is not None or not torch.equal(one,S9.pattern('q1',3,'K'))
    print(f"[test179] {a}: exact KV through the engine's update and attend, KVSIGN 1 against 0: {d[0]:.1e}, after slot 1 went to another question {d[1]:.1e}; each against dense in the plain basis {max(ed):.1e}; 32 of 32 patterns differ; KVSIGN 0 leaves update, attend, prefill the engine's own objects",'FAIL' if bad else 'PASS',flush=True);return bad
def one9(a,f,o):
    S=json.load(open(f));env(S);sys.argv=['refill179.py','--spec',f,'--out',o,'--no-graph'];M,g=load(S);G[0]=g;stub(g,S['driver'],S['rows'],int(os.environ['E93_MF']),o);g['W9'].S.hook=hook
    try: g['main']()
    except Kill: json.dump(DIG,open(o+'.dig0.json','w'));print('[test179] stopped as asked',flush=True);sys.exit(9)
    if os.path.exists(o+'.dig0.json'): z=json.load(open(o+'.dig0.json'));assert all(DIG.get(k,v)==v for k,v in z.items());DIG.update(z)
    json.dump(DIG,open(o+'.dig.json','w'));import torch;torch.save(TW,o+'.twin.pt')
    for n in sorted(SEEN): z=SEEN[n];print(f"[test179] {a} n {n:3d}: K coded / exact {sorted(z['K'])}, V coded / exact {sorted(z['V'])}; rows {sorted(z['rows'])}",flush=True)
    if o.endswith('_a.jsonl') and after(g,a): sys.exit(1)
    print('[test179] run complete',a,flush=True)
def dry9(f):
    S=json.load(open(f));env(S);sys.argv=['refill179.py','--spec',f,'--out','/tmp/dry179'];M,g=load(S)
    class Done(Exception): pass
    def stop(): raise Done
    def bm(): g['BN'].install();raise Done
    g['BN'].main,g['BR'].main=bm,stop
    try: g['main']();sys.exit('the engine was never called')
    except Done: print('[test179 dry]',os.path.basename(f),S['driver'],len(S['rows']),'rows in',M.RF.MF,'slots PASS',flush=True)
def all9(A_):
    import numpy as np;os.makedirs(W,exist_ok=True);fail=0;V=dict(os.environ,OMP_NUM_THREADS=os.environ.get('T179_T','2'),MKL_NUM_THREADS=os.environ.get('T179_T','2'));V.pop('RF_SAVE',None)
    [os.remove(x) for a in A_ for x in glob.glob(f'{W}/{a}_*') if os.path.isfile(x)];[shutil.rmtree(f'{W}/{a}_keep',ignore_errors=True) for a in A_]
    for a in A_: S=spec3(a);[json.dump(dict(S,mf=m),open(f'{W}/{a}_{k}.json','w')) for k,m in(('a',3),('b',12))]
    def go(a,k,sp,want=0,log='',**e): q=subprocess.Popen([sys.executable,'-u',os.path.join(HERE,'test179.py'),'one',a,f'{W}/{a}_{sp}.json',f'{W}/{a}_{k}.jsonl'],stdout=open(f'{W}/{a}_{k}{log}.log','w'),stderr=subprocess.STDOUT,env=dict(V,**e));q.w=(a,k,log,want);return q
    def end(P):
        nonlocal fail
        for q in P:
            a,k,log,want=q.w
            if q.wait()!=want: fail+=1;print('[test179] FAIL',a,k,'\n'+'\n'.join(l[:700] for l in open(f'{W}/{a}_{k}{log}.log').read().splitlines()[-16:]),flush=True)
    sv={a:dict(RF_SAVE=f'{W}/{a}_keep') for a in A_};end([go(a,'a','a') for a in A_]+[go(a,'c','a',9,'0',CPU162_KILL='900',**sv[a]) for a in A_]);end([go(a,'b','b') for a in A_]+[go(a,'c','a',**sv[a]) for a in A_]+[go(a,'d','a',KVSIGN='1') for a in A_])
    for a in A_:
        if not os.path.exists(f'{W}/{a}_a.jsonl.dig.json'): print('[test179]',a,'no output');continue
        t=open(f'{W}/{a}_a.log').read().splitlines();[print(l[:420]) for l in t if l.startswith('[test179]') or l.startswith('[w179]') or l.startswith('[j107] check w179') or 'attention against dense' in l or 'CHECKS' in l]
        try: K.check(f'{W}/{a}_a.json',f'{W}/{a}_a.jsonl')
        except AssertionError as e: fail+=1;print('[test179] FAIL',a,e)
        for k in 'bcd':
            if not os.path.exists(f'{W}/{a}_{k}.jsonl.dig.json'): continue
            bad,n,nz,le,_=cmp(f'{W}/{a}_a.json',f'{W}/{a}_a.jsonl',f'{W}/{a}_{k}.jsonl');fail+=bool(bad);i=json.load(open(f'{W}/{a}_{k}.jsonl.info.json'))['refill'];print(f"[test179] {a}: 3 slots with refill = {dict(b='12 slots, no refill',c='killed and started again',d='KVSIGN 1 (stub writes stored values), patterns checked in every slot')[k]}: tokens {le}, {n} states and caches, {nz} record arrays, rows taken over {len(i['saved'])}, ended by full memory {sum(v>0 for v in i['full'])}:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    if {'j','p'}<=set(A_) and all(os.path.exists(f'{W}/{a}_a.jsonl.twin.pt') for a in 'jp'):
        import torch;X,Y=(torch.load(f'{W}/{a}_a.jsonl.twin.pt') for a in 'jp');c=lambda k:128 if k[2]=='K' else 1;bad=[k for k in X if k not in Y or not torch.equal(X[k][:,c(k):],Y[k][:,c(k):])];n=sorted({k[0] for k in X});fail+=bool(bad) or not X;print(f"[test179] ours and PM-KVQ, one text, both 4 > 3 bit at 384 and 3 > 2 at 512 tokens: stored values at {len(n)} token counts from {n[0]} to {n[-1]}, {len(X)} looks, without PM-KVQ's exact first token and its K group (block 0): {'bit for bit the same PASS' if not bad else 'FAIL '+str(bad[:5])}")
    print('[test179]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1] if len(sys.argv)>1 else 'all'
    if m=='one': one9(*sys.argv[2:5])
    elif m=='dry': [subprocess.run([sys.executable,__file__,'dry1',f],check=True) for f in sys.argv[2:]]
    elif m=='dry1': dry9(sys.argv[2])
    else: all9([a for a in sys.argv[1:] if a!='all'] or list('jpsu'))
