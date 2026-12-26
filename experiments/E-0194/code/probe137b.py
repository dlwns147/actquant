"""probe137b.py: step 137 (b), 2 x 2 on old content: state at the cut from the exact run or from a run in the deployed compensated codec (HX1017, DB7), KV block that holds the fact at 3 bit or at the deployed signed 2 bit; control = another old block of 128 tokens.
Texts and cut = probe137.py (128 texts that ask the valid slot). PREFIX, three runs a text (E exact FP32 state, H HX1017, D DB7), FP32 weights, all with the deployed live KV: blocks of 128 at 3-bit KIVI once they leave the window (query p reads tokens below 128 (p // 128 - 1) stored).
  State codec = the torch reference of the deployed write (price102: enc, rsr, phase, fp8; compensation, refit, quad phase, RSR 32, FP8 queue of 8), every head at its plan's width with the plan's P103_ constants. As deployed: the prompt (51 tokens) leaves one plain encode at count 0, then every token is one write.
KV CONTENT of every cell: the exact-state run E, stored 3 bit below the window, exact inside. F: tokens 0-127 (holds prompt, all six facts) 3 -> signed 2 bit, slope one (joint115.enc / slope1f, their own source text, key (group, layer, role, block)). C: 128 filler tokens behind the facts, same code: block 1; if the correction lines begin inside it, the 128 tokens that end just before them.
Both lie below the deployed window at both gaps, so nothing is hidden and nothing is quantised that the engine would keep exact.
QUESTION from the cut on: exact arithmetic, no codec, same in every cell. m = log p(own word) - mean log p(the 4 other still valid words).
modes: check [part ..] (CPU) | run OUT.npz [N scenes per gap] (one GPU; first the deployed Triton kernels against the write used here) | read NPZ (numpy)"""
import sys,os,json,time,types,numpy as np
D0=os.path.dirname(os.path.abspath(__file__));import probe136 as Q6
A=Q6.A;PL=dict(H=('HX1017','E-0183/plans/HX1017.pt'),D=('DB7','E-0189/plans/DB7.pt'));CELL=['E3','EF','EC','H3','HF','HC','D3','DF','DC','Ex'];MO={};KV0=51
def mods():
    """price102 / price103 (codecs), joint115's signed code from its own source text"""
    if 'mP' in MO: return MO['mQ'],MO['mP'],MO['mJ']
    import torch,importlib.util,hashlib,inspect,zlib
    for a,b in(('S','2048'),('HOR','2048')): os.environ.setdefault(a,b)
    import price103 as P,price102 as Q
    s=importlib.util.spec_from_file_location('kvarn195',os.path.join(D0,'..','..','E-0195','code','kvarn.py'));kv=importlib.util.module_from_spec(s);s.loader.exec_module(kv);sha=hashlib.sha256(''.join(inspect.getsource(f) for f in(kv.imb,kv.varn,kv.codec,kv.signed)).encode()).hexdigest()[:16];t=open(os.path.join(D0,'joint115.py')).read();assert f"PIN='{sha}'" in t,'kvarn.py is not the pinned one'
    J=dict(torch=torch,zlib=zlib,kvarn=kv,D=256,H=4,BF=torch.bfloat16,EF=types.SimpleNamespace(HP=types.SimpleNamespace(hadamard=lambda n,dev:P.had(n,torch.empty(0,device=dev)))));exec(t[t.index('def signs('):t.index('# ---------------------------------------------------------------- the two arenas')],J);MO.update(mQ=Q,mP=P,mJ=J);return Q,P,J
# ---------------------------------------------------------------- state codec
class Plan:
    def __init__(s,dev):
        import torch
        s.U=np.load(A+'E-0191/out/coef/P75_const.npz')['U'];s.p={}
        for n,(name,f) in PL.items():
            q=torch.load(A+f,map_location='cpu',weights_only=False)['plan'];z=np.load(A+f'E-0191/out/coef/P103_{name}_cmp.npz');assert str(z['plan'])==name and (float(z['kap']),float(z['tau']))==(.5,.05);s.p[n]=dict(b=np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int),w=np.stack([np.asarray(q[j][1],dtype=np.float32) for j in sorted(q)]),h=np.stack([z[x] for x in('ah','bh','ch')],-1).astype(np.float32))
        s.dev=dev
    def rows(s,j,kinds):
        """constants of the head rows of `kinds` (plan of every row), sorted by width; ix = their places in row x 32 + head"""
        import torch
        b=np.concatenate([s.p[k]['b'][j] for k in kinds]);ix=np.argsort(b,kind='stable');t=lambda x:torch.tensor(x[ix],device=s.dev);cat=lambda n:np.concatenate([s.p[k][n][j] for k in kinds]);u=[int(x) for x in np.unique(b)];n=np.cumsum([0]+[int((b==x).sum()) for x in u]);h=torch.tensor(ix%32,device=s.dev)
        return dict(ix=torch.tensor(ix,device=s.dev),w=t(cat('w')),h=t(cat('h')),U=torch.tensor(s.U[j],device=s.dev).float()[h],psi=mods()[0].psi32(j,s.dev)[h],sl=[(x,slice(int(n[i]),int(n[i+1]))) for i,x in enumerate(u)])
def cut(y):
    """FP32 cut (not rounded) to FP16 when MO['f16']: Triton's cast to FP8 on sm_89 cards (L40S, RTX 4090) is cvt.rz.f16.f32, then cvt.rn to e4m3; sm_90 and later (H100, H200, RTX PRO 6000) round once"""
    import torch
    if not MO.get('f16'): return y
    h=y.half();return torch.where(h.float().abs()>y.abs(),torch.nextafter(h,torch.zeros_like(h)),h).float()
def card(dev): import torch;MO['f16']=getattr(dev,'type',str(dev)[:4])=='cuda' and torch.cuda.get_device_capability(dev)==(8,9);return MO['f16']
def codec():
    """price102.enc and price102.fp8 from their own source text, three changes: (1) a division by a plain number becomes one by a tensor (torch on a GPU turns x / 448 into x * (1 / 448), one last digit off the kernel's div_rn, and BF16 values
    lie on FP8 rounding ties often enough for this to flip codes); (2) the cast to FP8 is the card's own (`cut`); (3) `hf` (rounding of the scales to FP16) goes through MO['hf'], so that the kernel check can look at it"""
    if 'E' not in MO:
        import inspect;Q=mods()[0];a,b=inspect.getsource(Q.enc),inspect.getsource(Q.fp8);assert a.count('.abs()/qm)')==1 and b.count('.float()/448;')==1 and b.count('((x.float()/q[...,None]).clamp(-448,448).to(')==1 and a.count('hf(')==3
        G=dict(Q.__dict__,hf=lambda z:MO.get('hf',Q.hf)(z),cut=cut);exec(a.replace('.abs()/qm)','.abs()/x.new_tensor(float(qm)))')+b.replace('.float()/448;','.float()/x.new_tensor(448.).float();').replace('((x.float()/q[...,None]).clamp(-448,448).to(','(cut((x.float()/q[...,None]).clamp(-448,448)).to('),G);MO['E']=(G['enc'],G['fp8'])
    return MO['E']
def narrow(S,c,t):
    """= price103.narrow, each head at its own width"""
    import torch
    Q=mods()[0];enc=codec()[0];return torch.cat([enc(S[s],b,c['w'][s],Q.phase(t[s],c['psi'][s]) if b==2 else None)[0] for b,s in c['sl']])
def write(M,P,Vq,k,v,g,be,t,c,q):
    """= price102.write without its law part, each head at its own width; last output: what the deployed kernel adds to the token's own readout (it reads the queue after its FP8 rounding, gdn126s `dl`)"""
    import torch
    Q=mods()[0];enc,fp8=codec();x=Q.x2;HP=x(g)*(P-x(be)*k[:,None]*(P@k[...,None]));HR=fp8(HP);T0=HR[:,0,:,None]*Vq[:,0,None];Y=x(g)*(M-x(be)*k[:,:,None]*(k[:,None]@M));T=Y+T0;h=c['h'];cr=x(h[:,0])*M+x(h[:,1])*(Y-M)+x(h[:,2])*(T-Y)
    y=[torch.cat(q) for q in zip(*[enc(T[s],b,c['w'][s],Q.phase(t[s],c['psi'][s]) if b==2 else None,cr[s]) for b,s in c['sl']])];bk=be[:,None]*k;return Q.rsr(*y,c['U']),torch.cat([HR[:,1:],fp8(bk)[:,None]],1),torch.cat([Vq[:,1:],fp8(v)[:,None]],1),(((HR-HP)@q[...,None])*Vq).sum(1)
# ---------------------------------------------------------------- model parts
def fw(self,j,x):
    """grad194.fw: from zero (prefix; codec from the prompt's end on when MO['kinds'] is set; memory of row r kept after its P[r] tokens) or from a memory (question, exact arithmetic)"""
    import torch,grad194 as G;F=G.F
    B,T,_=x.shape;kz=self.conv1d.kernel_size[0]-1;m=self.in_proj_qkv(x).transpose(1,2);z=self.in_proj_z(x);be=self.in_proj_b(x).float().sigmoid();g=(-self.A_log.float().exp()*F.softplus(self.in_proj_a(x).float()+self.dt_bias)).exp();mem=MO.get('mem');P=MO.get('P');kd=MO.get('kinds')
    if P: MO['C'][j]=torch.stack([m[r,:,p-kz:p] for r,p in enumerate(P)]).clone();MO['S'][j]=torch.empty(B,32,self.head_k_dim,self.head_v_dim,device=x.device)
    m=F.silu(F.conv1d(torch.cat([mem['C'][j] if mem else m.new_zeros(B,m.shape[1],kz),m],2),self.conv1d.weight,None,groups=self.conv_dim)).transpose(1,2);q,k,v=torch.split(m,[self.key_dim,self.key_dim,self.value_dim],-1);rp=self.num_v_heads//self.num_k_heads
    n2=lambda y:G.MQ.l2norm(y.reshape(B,T,-1,self.head_k_dim).float(),dim=-1,eps=1e-6).repeat_interleave(rp,2);f=lambda y:y.transpose(0,1).reshape(T,B*32,*y.shape[3:]).contiguous();q,k,v,g,be=f(n2(q)/self.head_k_dim**.5),f(n2(k)),f(v.reshape(B,T,32,-1).float()),f(g),f(be)
    S=mem['S'][j].flatten(0,1).clone() if mem else q.new_zeros(B*32,q.shape[-1],v.shape[-1]);o=torch.empty_like(v);cod=bool(kd) and j in MO.get('only',range(24))
    if cod: c=MO['plan'].rows(j,kd);ix=c['ix'];tt=torch.zeros(len(ix),dtype=torch.long,device=x.device);Pq=q.new_zeros(len(ix),8,128);Vq=Pq.clone()
    if j==MO.get('rec'): MO['recd']=(k,v,g,be,q)
    for t in range(T):
        kt,gt=k[t],g[t][:,None];S.mul_(gt[...,None]).baddbmm_(kt[...,None],(be[t][:,None]*(v[t]-(kt[:,None]@S)[:,0]))[:,None]);o[t]=(q[t][:,None]@S)[:,0]      # g is already in S here, so k'S is g k'S of the other files
        if cod and t==KV0-1: M=narrow(S[ix],c,tt);S[ix]=M
        elif cod and t>=KV0: M,Pq,Vq,dl=write(M,Pq,Vq,kt[ix],v[t][ix],g[t][ix],be[t][ix],tt+t-KV0+1,c,q[t][ix]);o[t].index_add_(0,ix,dl);S[ix]=M+Pq.transpose(1,2)@Vq
        if P:
            for r,p in enumerate(P):
                if p==t+1: MO['S'][j][r]=S[r*32:r*32+32]
    o=o.reshape(T,B,32,-1).transpose(0,1);return self.out_proj(self.norm(o.reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim)).reshape(B,T,-1))
def kv3(x,role):
    """whole blocks of [rows, heads, n, D] at the deployed 3-bit code"""
    P=mods()[1];return P.on4(P.kvc,x.bfloat16(),role,16,3).to(x)
def att(mod,q,k,v,mask,dropout=0.,scaling=None,**kw):
    """in the engine's rotated basis. Prefix: live 3-bit store behind the window; question: memory as given, then exact"""
    import torch
    P=mods()[1];H=P.had(q.shape[-1],q);q,k,v=q@H,k@H,v@H;l,T,mem=mod.layer_idx,q.shape[2],MO.get('mem');M=lambda n,e,a:torch.ones(n,e,dtype=torch.bool,device=q.device).tril(a)
    if mem: k,v=torch.cat([mem['K'][l],k],2),torch.cat([mem['V'][l],v],2);o=P.satt(q,k,v,M(T,k.shape[2],k.shape[2]-T),scaling)
    else:
        n=0 if MO.get('kv16') else max(0,(T-1)//128-1)*128;sk,sv=(kv3(y[:,:,:n],r) if n else y[:,:,:0] for y,r in((k,'K'),(v,'V')));o=torch.empty_like(q)
        for a in range(0,T,128): e=min(a+128,T);t=min(n,128*max(0,a//128-1));o[:,:,a:e]=P.satt(q[:,:,a:e],torch.cat([sk[:,:,:t],k[:,:,t:e]],2),torch.cat([sv[:,:,:t],v[:,:,t:e]],2),M(e-a,e,a),scaling)
        if 'KV' in MO: MO['KV'][l]=(k.clone(),v.clone())
    return (o@H.T).transpose(1,2).contiguous(),None
def go(m,ids,start=0,**kw):
    """-> log-probabilities after each row's last token"""
    import torch,grad194 as G
    for n in('mem','P','kinds','KV','S','C','kv16','rec'): MO.pop(n,None)
    MO.update(kw);I=torch.zeros(len(ids),max(map(len,ids)),dtype=torch.long)
    for r,x in enumerate(ids): I[r,:len(x)]=torch.tensor(x)
    p=(torch.arange(I.shape[1])+start)[None].expand(len(I),-1).to(G.dev)
    with torch.no_grad(): h=m.model(inputs_embeds=m.model.embed_tokens(I.to(G.dev)),position_ids=p,use_cache=False).last_hidden_state;return torch.log_softmax(m.lm_head(torch.stack([h[r,len(x)-1] for r,x in enumerate(ids)])).float(),-1)
def load_texts(n):
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');enc=lambda s:T(s,add_special_tokens=False).input_ids;X=[t for t in json.load(open(Q6.TX)) if t['rep']!=t['ask']];gs=sorted({t['gap'] for t in X});X=[t for g in gs for t in [t for t in X if t['gap']==g][:2*n]]
    for t in X:
        s=t['text'];ln=lambda i:len(enc(s[:i]));P=t['P']=ln(s.rindex('\nNow I need House')+1);a=ln(min(s.index('\nNo, House'),s.index('\nYes, House'))+1);assert ln(s.index('Let me write the list.'))==KV0 and T.decode(t['ids'][P:]).startswith('Now I need House');t['t']=128*(P//128-1);t['c0']=min(128,a-128)
        assert t['pos'][t['ask']]<=t['fe']<t['c0'] and t['fe']<128 and t['c0']+128<=min(a,t['t'])      # fact in block 0; control = filler only; both behind the window
        w=[enc(' '+x.split(' = ')[1][:-1])[0] for x in s.split('Let me write the list.\n')[1].split('\n')[:6]];ab=[t['ids'][t['pos'][x]] for x in 'AB'];oth=[x for x in w if x not in ab];assert len(oth)==4 and t['cur'] in ab;t['w']=[t['cur'],*oth,*t['alt'][t['ask']]]
    return X,gs
def cells(t,kv,r):
    """KV of the text under 3 / F / C / x (exact): dict layer -> [K, V] each [1, heads, P, D]"""
    import torch
    J=mods()[2];o={n:({},{}) for n in '3FCx'};P,T=t['P'],t['t'];kvs=[kv[l] for l in sorted(kv)];ls=sorted(kv);gr=f"t136_{t['scene']}_{t['rep']}"
    for i,role in enumerate('KV'):
        X=torch.stack([y[i][r,:,:P] for y in kvs]);B=X.clone();B[:,:,:T]=kv3(X[:,:,:T],role)
        for n in '3FCx':
            Y=(X if n=='x' else B).clone()
            if n in 'FC': a=0 if n=='F' else t['c0'];Y[:,:,a:a+128]=J['enc'](B[:,:,a:a+128].bfloat16(),role,[(gr,l,role,int(n=='C')) for l in ls],J['slope1f']).to(Y)
            for q,l in enumerate(ls): o[n][i][l]=Y[q:q+1]
    return o
def run(out,n,test=False):
    import torch,grad194 as G
    X,gs=load_texts(n);G.fw=fw;G.att=att;m=G.load();mods();card(G.dev);MO['plan']=Plan(G.dev);nb=lambda:torch.cuda.max_memory_allocated()/2**30;print('texts',len(X),'control starts at',sorted({t['c0'] for t in X}),'stored tokens',sorted({t['t'] for t in X}),flush=True)
    big=lambda a,b:float((a-b).abs()[b>-12].max());t=X[0];L=[l.linear_attn for l in m.model.layers if hasattr(getattr(l,'linear_attn',None),'_o')];F=[l.forward for l in L];a=go(m,[t['ids']],kv16=True)
    for l in L: l.forward=l._o
    b=go(m,[t['ids']],kv16=True)
    for l,f in zip(L,F): l.forward=f
    e=big(a,b);print('exact state and KV against the unchanged model',f'{e:.1e}','PASS' if e<.05 else 'FAIL',flush=True);assert e<.05 and len(L)==24
    if not test:
        go(m,[t['ids'][:t['P']]],P=[t['P']],S={},C={},rec=17);k,v,g,be=MO.pop('recd')
        for n_ in PL: kernels(G.dev,MO['plan'].p[n_]['b'][17].tolist(),17,64,(k,v,g,be),MO['plan'].p[n_])
    BT=int(os.environ.get('BT',72000));O=[];ALL=[];t1=time.time()
    for g_ in gs:
        q=sorted([t for t in X if t['gap']==g_],key=lambda t:t['P']);c=max(1,min(32,BT//(2*q[-1]['P'])))
        for i in range(0,len(q),c):
            t0=time.time();b=q[i:i+c];P=[t['P'] for t in b];pre=[t['ids'][:p] for t,p in zip(b,P)];ME={}
            KV={};go(m,pre,P=P,S={},C={},KV=KV);ME['E']=(MO['S'],MO['C']);kinds=['H']*len(b)+['D']*len(b);go(m,pre*2,P=P*2,S={},C={},kinds=kinds);nn=len(b);ME['H'],ME['D']=(tuple({j:x[j][s] for j in x} for x in(MO['S'],MO['C'])) for s in(slice(0,nn),slice(nn,None)));d=0.
            for r,t in enumerate(b):
                kv=cells(t,KV,r);f=lambda y,l:torch.cat([y(c_) for c_ in CELL]);mem=dict(S={j:torch.cat([ME[c_[0]][0][j][r:r+1] for c_ in CELL]) for j in range(24)},C={j:torch.cat([ME[c_[0]][1][j][r:r+1] for c_ in CELL]) for j in range(24)},K={l:torch.cat([kv[c_[1]][0][l] for c_ in CELL]) for l in KV},V={l:torch.cat([kv[c_[1]][1][l] for c_ in CELL]) for l in KV});y=go(m,[t['ids'][t['P']:]]*len(CELL),start=t['P'],mem=mem)
                if r==0 and t['P']//128==(len(t['ids'])-1)//128: d=big(y[:1],go(m,[t['ids']]));assert d<2e-3,('question from the memory differs from the uninterrupted exact-state run',d)
                er=[[float(((ME[n_][0][j][r]-ME['E'][0][j][r]).square().sum()/ME['E'][0][j][r].square().sum()).sqrt()) for j in range(24)] for n_ in 'HD'];ke=[[float(((kv[n_][z][l]-kv['3'][z][l]).square().sum()/kv['3'][z][l][:,:,(0 if n_=='F' else t['c0']):(128 if n_=='F' else t['c0']+128)].square().sum()).sqrt()) for z in(0,1) for l in kv['3'][z]] for n_ in 'FC'];O.append((y[:,t['w']].cpu().numpy(),y.argmax(-1).cpu().numpy(),er,ke));ALL.append(t)
            print(f'batch gap {g_} texts {i+1}-{i+nn} of {len(q)}, prefix {P[-1]}, {time.time()-t0:.0f} s peak {nb():.0f} GB | base against uninterrupted {d:.1e} | relative state error H {np.median([o[2][0] for o in O[-nn:]]):.3f} D {np.median([o[2][1] for o in O[-nn:]]):.3f}, KV 3 -> 2 F {np.median([o[3][0] for o in O[-nn:]]):.3f} C {np.median([o[3][1] for o in O[-nn:]]):.3f} | right '+' '.join(f'{c_} {np.mean([o[1][k]==t["cur"] for o,t in zip(O[-nn:],b)]):.2f}' for k,c_ in enumerate(CELL)),flush=True)
            np.savez_compressed(out,lp=np.stack([o[0] for o in O]),am=np.stack([o[1] for o in O]),serr=np.array([o[2] for o in O]),kerr=np.array([o[3] for o in O]),w=np.array([t['w'] for t in ALL]),c0=[t['c0'] for t in ALL],P=[t['P'] for t in ALL],cells=CELL,done=len(ALL)==len(X),**{k:np.array([t[k] for t in ALL]) for k in('scene','gap','rep','ask','cur')})
    print(f'ok {out} texts {len(ALL)} {time.time()-t1:.0f} s')
# ---------------------------------------------------------------- the deployed kernels
class Snap:
    """the scales of one write against the scales the kernel stored. Both sides fit the same formula in FP32 but add 32 to 128 numbers in another order, so a scale whose unrounded value lies on the edge between two FP16 numbers may be rounded the other way.
    Counts the scales that differ, whether each is such an edge (neighbours in FP16, unrounded value within TOL of the middle; a column scale also when the edge was its first guess c0, which it is fitted from), and goes on with the kernel's scale, so that everything after it is compared one to one"""
    TOL=4e-6
    def __init__(s,fac): s.f=fac;s.i=0;s.n=s.d=s.x=0;s.far=0.
    def __call__(s,z):
        import torch
        y=z.half();h=y.float();up,dn=(torch.nextafter(y,torch.full_like(y,e)).float() for e in(torch.inf,-torch.inf));edge=torch.minimum((z-(h+up)/2).abs(),(z-(h+dn)/2).abs())/z.abs().clamp_min(1e-30);w,k=divmod(s.i,3);s.i+=1
        if k==1: s.c0=edge<s.TOL;return h
        st=s.f[w][k//2];st=torch.where((h==0)&(st<=6e-8),h,st);df=h!=st;ok=df&(edge<s.TOL)&((st==up)|(st==dn))
        if k==2: ok|=df&s.c0
        s.n+=df.numel();s.d+=int(df.sum());s.x+=int((df&~ok).sum());bx=df&~ok;s.bad=getattr(s,'bad',[])+[(w,k,*q) for q in torch.stack([y_.expand_as(h)[bx].double() for y_ in(z,h,st,edge)],-1).tolist()][:4];s.far=max(s.far,float(edge[df&ok&(edge<s.TOL)].max()) if (ok&(edge<s.TOL)).any() else 0.);return st
def kernels(dev,bits,ly,N,rec=None,pl=None,shim='',plant='',t0=0,tell=True,made=False):
    """deployed launches (cmp191.kernel_checks: decode of M0, state step, compensation, RSR) on stored codes, from an empty state over N recorded tokens (rec = k, v, g, be, q; None: random). Before every write their state is decoded and the write of this file is made from it.
    PASS: (1) scales differ only where the unrounded value is an FP16 rounding edge, at most 1 in 1,000; (2) with the kernel's scales put in, at most 1 in 10,000 stored values differ (ties of RSR and of the dither); (3) queue: at most 1 in 10,000 FP8 numbers differ, by one FP8 step; (4) at most 1 % of the BF16 outputs differ.
    Told: the difference against the write's own error, and both codecs in closed loop against the exact state. plant: a wrong write that must FAIL"""
    import torch;sys.path[:0]=[os.path.join(D0,'..','..',*x) for x in(('E-0191','code'),('E-0190','code'),('E-0190','codeq'))]
    if shim:
        import trishim190 as TR
        t_to,f0=TR.T.to,TR.fake
        if shim!='cpu':      # stand-in for a card: other order of addition (halves of halves), exp and sqrt off by up to 2e-7 (ex2.approx, sqrt.approx), on sm_89 the cast to FP8 through a cut to FP16
            def ts(t,a):
                t=t.movedim(a,-1)
                while t.shape[-1]>1: t=torch.nn.functional.pad(t,(0,t.shape[-1]%2));t=t[...,::2]+t[...,1::2]
                return t[...,0]
            ap=lambda f:TR.f1(lambda x:f(x)*(1+2e-7*torch.sin(x.double()*1e7)).float())
            def fk(): d=f0();d['triton.language'].__dict__.update(sum=TR.red(ts),exp=ap(torch.exp),sqrt=ap(torch.sqrt));return d
            TR.fake=fk
            if MO.get('f16'): TR.T.to=lambda s,d,bitcast=False:t_to(TR.T(cut(s.t)) if d==torch.float8_e4m3fn and not bitcast else s,d,bitcast)
        z=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k'));K9,GS,G9=z.cmp191k,z.gdn126s,z.gdn190r
        TR.fake=f0
    else: import cmp191k as K9,gdn126s as GS,gdn190r as G9
    import test190s1 as TS,replay187 as RP;Q=mods()[0];H=len(bits);Hk=H//2;m=1;torch.manual_seed(ly);L,d=TS.make_layer(bits,m,dev,10+ly);[y.zero_() for y in d.values() if not made];tt=torch.full((m,),5 if made else 1,dtype=torch.int32,device=dev);mode=torch.full((m,),2,dtype=torch.int32,device=dev);X=torch.zeros(m,H,128,128,device=dev);Y=torch.zeros_like(X)
    UT=torch.tensor(np.load(A+'E-0190/out/basis_all/rsr_table_all.npz')['UT']).float()[:,ly,:H].contiguous().to(dev);st,cs=torch.zeros(m,H,3,device=dev),torch.zeros(m,H,5,device=dev);b=np.array(bits);o=np.argsort(b,kind='stable');ix=torch.tensor(o,device=dev);u=np.unique(b);n=np.cumsum([0]+[(b==x).sum() for x in u])
    if pl: L.w=torch.tensor(pl['w'][ly]).to(L.w)
    co=(torch.tensor(pl['h'][ly]) if pl else torch.stack([.004*torch.rand(H),.5*torch.rand(H),.5*torch.rand(H)],1)).float().to(dev).contiguous();h=co[ix].clone()
    if plant=='no compensation': h*=0
    if plant=='constants 5 % off': h*=1.05
    c=dict(w=L.w.to(dev).float()[ix],h=h,U=UT[0,ix,:,:8],psi=Q.psi32(ly,dev)[ix],sl=[(int(x),slice(int(n[i]),int(n[i+1]))) for i,x in enumerate(u)]);keep=codec(),Q.rsr
    if plant=='no FP8 queue': MO['E']=(keep[0][0],lambda x:x)
    if plant=='FP8 rounded once':MO['E']=(keep[0][0],Q.fp8)
    if plant=='no RSR': Q.rsr=lambda o,*a:o
    if plant=='phase one write late': c['psi']=c['psi']+1
    f8=lambda a,s:a.view(torch.float8_e4m3fn).float()*s[...,None];queue=lambda:[f8(d[p][0],d[p+'s'][0]).transpose(0,1)[ix] for p in('qp','qv')]
    def fac(): return [[torch.stack([d['aux'][0,L.heads[q][2]:L.heads[q][2]+L.heads[q][4]].float()[slice(0,128*(4 if x==2 else 1)) if z_==0 else slice(128*(4 if x==2 else 1),None)].view(*((128,-1) if z_==0 else (1,128))) for q in o[s]]) for z_ in(0,1)] for x,s in c['sl']]
    R=dict(raw=0,tot=0,after=0,sd=0,sn=0,sx=0,far=0.,qd=0,qn=0,qs=0,od=0,on=0,bad=[]);D=torch.zeros(3,H,device=dev);hit=torch.zeros(H,device=dev);Z=lambda *a:torch.zeros(H,*a,device=dev);So,Mc,Pc,Vc=Z(128,128),Z(128,128),Z(8,128),Z(8,128);l2=lambda y:RP.l2n(y.float()).repeat_interleave(2,0)[ix];E=[];LOG=[];R['log']=LOG
    for i in range(N):
        if rec is None: inp=TS.inputs(m,H,Hk,dev,1000*ly+i)
        else: k_,v_,g_,b_,q_=(y[t0+i][:H] for y in rec);inp=((q_[::2]*128**.5).bfloat16().contiguous(),k_[::2].bfloat16().contiguous(),v_.bfloat16().contiguous(),g_.log().contiguous(),b_.bfloat16().contiguous())
        K9.m0(L,d,Y,mode,tt,ly,1);M=Y.view(H,128,128)[ix].clone();P,V=queue();q,k=l2(inp[0])*128**-.5,l2(inp[1]);v,g,be=inp[2].float()[ix],inp[3].float().exp()[ix],inp[4].float()[ix];up=lambda S:(lambda S:S+(be[:,None]*k)[...,None]*(v-(k[:,None]@S)[:,0])[:,None])(Q.x2(g)*S);S=up(M+P.transpose(1,2)@V);T=torch.full((H,),int(tt[0]),device=dev)
        oo=TS.deployed(GS,L,d,X,inp,Hk,tt,ly,mode.clamp(max=1),True);K9.comp(L,d,X,Y,inp[1],inp[3],inp[4],co,cs,mode,tt,.5,.05,ly,1,True,Hk);G9.step(L,d,X,mode,tt,UT,st,32.,ly,1);tt+=1;K9.m0(L,d,Y,mode,tt,ly,1);W=Y.view(H,128,128)[ix];P2,V2=queue();top=torch.maximum(W.abs().amax((1,2),keepdim=True),1e-3*S.abs().amax((1,2),keepdim=True));ne=lambda A_:((W-A_).abs()/top>1e-5)
        Mn,Pn,Vn,dl=write(M,P,V,k,v,g,be,T,c,q);dl=dl*(plant!='no queue term in the output');e=ne(Mn);LOG.append(torch.stack([((W-Mn).abs()/W.abs().amax((1,2),keepdim=True)>1e-5).sum((1,2)).float(),e.sum((1,2)).float(),(W.square().sum((1,2))/S.square().sum((1,2))).sqrt(),(W-Mn).square().sum((1,2)).sqrt()/S.square().sum((1,2)).sqrt()]).cpu());R['raw']+=int(e.sum());R['tot']+=e.numel();hit+=e.flatten(1).any(1)
        z=MO['hf']=Snap(fac());Ms=write(M,P,V,k,v,g,be,T,c,q)[0];MO.pop('hf');R['after']+=int(ne(Ms).sum());R['sd']+=z.d;R['sn']+=z.n;R['sx']+=z.x;R['far']=max(R['far'],z.far);R['bad']=(R['bad']+[(i,*q) for q in z.bad])[:12]
        for a,b2 in((P2,Pn),(V2,Vn)): s=a.abs().amax(-1,keepdim=True).clamp_min(1e-30)/448;x,y=a/s,b2/s;w=(x-y).abs();gp=torch.exp2(torch.floor(torch.log2(torch.maximum(x.abs(),y.abs()).clamp_min(2**-6)*(1-1e-5)))-3);df=w>1e-3*gp;R['qd']+=int(df.sum());R['qn']+=df.numel();R['qs']+=int((w>1.01*gp).sum())
        ro=((q[:,None]@S)[:,0].bfloat16().float()+dl).bfloat16();df=ro!=oo[ix];R['od']+=int(df.sum());R['on']+=df.numel()
        D+=torch.stack([(W-Mn).square().sum((1,2)),(W+P2.transpose(1,2)@V2-S).square().sum((1,2)),(W-Ms).square().sum((1,2))])
        So=up(So);Mc,Pc,Vc,_=write(Mc,Pc,Vc,k,v,g,be,T,c,q);n2=lambda y:y.square().sum((1,2));Sk,Sw=W+P2.transpose(1,2)@V2,Mc+Pc.transpose(1,2)@Vc;E.append(torch.stack([n2(Sk-So),n2(Sw-So),n2(Sk-Sw),n2(So)]))
    MO['E'],Q.rsr=keep
    if shim: TR.T.to=t_to
    f=lambda a,b_:R[a]/max(1,R[b_]);ok=[R['sx']==0 and f('sd','sn')<=1e-3,f('after','tot')<=1e-4,f('qd','qn')<=1e-4 and R['qs']==0,f('od','on')<=1e-2];E=torch.stack(E)[N//4:].mean(0);rel=(E[:3]/E[3]).sqrt().cpu();r1=(D[0]/D[1]).sqrt().cpu();bs=torch.tensor(b[o])
    if tell:
        print(f'deployed kernels against the write used here{" [PLANTED: "+plant+"]" if plant else ""}, layer {ly}, {N} writes, {H} heads {dict(zip(u.tolist(),np.diff(n).tolist()))}, {"real" if rec else "random"} inputs: scales that differ {R["sd"]} of {R["sn"]}, not on a rounding edge {R["sx"]} (largest distance {R["far"]:.0e}) {ok[0]}; stored values that differ {R["raw"]} of {R["tot"]} (in {int(hit.sum())} of {N*H} head-writes), with the kernel\'s scales {R["after"]} ({f("after","tot"):.1e}) {ok[1]}; FP8 queue {R["qd"]} of {R["qn"]}, by more than one step {R["qs"]} {ok[2]}; BF16 output {R["od"]} of {R["on"]} ({f("od","on"):.1e}) {ok[3]} ->','PASS' if all(ok) else 'FAIL',flush=True)
        if not plant: print('   difference of one write / its own error, by head: median',f'{float(r1.median()):.3f} largest {float(r1.max()):.3f} | closed loop, relative error of the state: kernels / write used here / apart, median by width',{int(x):[round(float(rel[i][bs==x].median()),4) for i in range(3)] for x in u},f'| ratio of the two errors by head {float((rel[1]/rel[0]).min()):.3f} to {float((rel[1]/rel[0]).max()):.3f}, all heads {float((E[1].sum()/E[0].sum()).sqrt()):.4f}',flush=True)
    return ok,R,r1,rel,hit.cpu(),o
# ---------------------------------------------------------------- reading
def read(z,quiet=False):
    say=(lambda *a:None) if quiet else print;lp=z['lp'].astype(float);sc=z['scene'];ce=[str(c) for c in z['cells']];m0=lp[:,:,0]-lp[:,:,1:5].mean(2);m1=lp[:,:,0]-lp[:,:,5:7].mean(2);R=np.random.default_rng(0);hit=z['am']==z['cur'][:,None];n=len(lp);V={}
    if not bool(z.get('done',True)): say('NOT ALL TEXTS ARE DONE: no verdict')
    def part(m,s,tag,pl):
        u=np.unique(sc[s]);J=np.random.default_rng(1).integers(0,len(u),(10000,len(u)));g=lambda c:m[:,ce.index(c)];b=g('E3');X=dict(state=b-g(pl+'3'),fact=b-g('EF'),ctl=b-g('EC'),bf=b-g(pl+'F'),bc=b-g(pl+'C'));X['I']=X['bf']-X['state']-X['fact'];X['Ic']=X['bc']-X['state']-X['ctl'];X['d']=X['I']-X['Ic'];X['sum']=X['state']+X['fact'];X['ex']=X['d']-.1*X['sum'];X['Ix']=X['I']-.1*X['sum']
        q={}
        for k,x in X.items(): a=np.array([x[s&(sc==i)].mean() for i in u]);q[k]=(a.mean(),*np.percentile(a[J].mean(1),(2.5,97.5)))
        f=lambda k:f'{q[k][0]:+.3f} [{q[k][1]:+.3f}, {q[k][2]:+.3f}]';say(f'  {tag}: loss by state {f("state")} | fact block {f("fact")} | control block {f("ctl")} | state + fact {f("bf")} | state + control {f("bc")}\n     I {f("I")} | I control {f("Ic")} | I - control {f("d")} | 10 % of the summed single losses {.1*q["sum"][0]:+.3f}; I - control less that 10 % {f("ex")}');return q
    al=np.ones(n,bool);say(f'texts {n}, scenes {len(set(sc.tolist()))} | right by cell (Ex = exact state, exact KV):',{c:round(float(hit[:,k].mean()),3) for k,c in enumerate(ce)});[say(f'   gap {g}:',{c:round(float(hit[z["gap"]==g,k].mean()),3) for k,c in enumerate(ce)}) for g in np.unique(z['gap'])]
    say('relative error, median: state HX1017 / DB7',np.median(z['serr'],(0,2)).round(3).tolist(),'| 3 -> signed 2 bit, fact / control block',np.median(z['kerr'],(0,2)).round(3).tolist(),'| control starts at',dict(zip(*(x.tolist() for x in np.unique(z['c0'],return_counts=True)))))
    for pl,nm in(('H','HX1017'),('D','DB7')):
        say(f'== {nm}, margin against the 4 other valid words, nats');q=part(m0,al,'FROZEN, both gaps',pl);one=q['state'][1]>0 and q['fact'][1]>0;t=.1*q['sum'][0];V[nm]='NIL' if not one or q['d'][2]<t else 'JOINT' if q['d'][1]>0 and q['I'][0]>=t else 'OPEN';say(f'  -> {V[nm]}: single losses above 0 {one} (state {q["state"][1]>0}, fact block {q["fact"][1]>0}); I above control {q["d"][1]>0}; I at least 10 % {q["I"][0]>=t}; upper end of I - control under 10 % {q["d"][2]<t}')
        for g in np.unique(z['gap']): part(m0,z['gap']==g,f'told, gap {g}',pl)
        part(m1,al,'told, margin against the 2 exchange words',pl);k=[ce.index(c) for c in('E3',pl+'3','EF','EC',pl+'F',pl+'C')];h=hit[:,k].mean(0);say(f'  told, right answers lost, points: state {100*(h[0]-h[1]):+.1f}, fact block {100*(h[0]-h[2]):+.1f}, control {100*(h[0]-h[3]):+.1f}, state + fact {100*(h[0]-h[4]):+.1f}, state + control {100*(h[0]-h[5]):+.1f}')
    v='JOINT' if 'JOINT' in V.values() else 'NIL' if set(V.values())=={'NIL'} else 'OPEN';say('FROZEN VERDICT:',v if bool(z.get('done',True)) else 'none yet',V);return v,V
# ---------------------------------------------------------------- CPU checks
def ck_write():
    import torch;torch.set_grad_enabled(False);Q,P,J=mods();pl=Plan('cpu');z=np.load(A+'E-0191/out/coef/P75_const.npz');print('row weights of the plans = those of the price constants:',{n:bool(np.array_equal(p['w'],z['w'])) for n,p in pl.p.items()},'| widths',{n:dict(zip(*(x.tolist() for x in np.unique(p['b'],return_counts=True)))) for n,p in pl.p.items()});assert np.array_equal(np.load(A+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0][...,:8].astype(np.float32),pl.U)
    torch.manual_seed(0);R=torch.randn;j=17;c=pl.rows(j,['H','D']);ix=c['ix'];n=64;k=R(n,128);k/=k.norm(dim=1,keepdim=True);v,g,be=R(n,128),.85+.15*torch.rand(n),torch.rand(n);S=(R(n,128,6)@R(n,6,128))*.3+R(n,128,128)*.2;p,u=Q.fp8(R(n,8,128)*.05),Q.fp8(R(n,8,128));t=torch.full((n,),77);b=torch.cat([torch.full((s.stop-s.start,),w) for w,s in c['sl']]);a=dict(w=c['w'],psi=c['psi'],U=c['U'],h=c['h'][None],a=c['h'][None]*0);M,Pn,Vn,_=write(S,p,u,k,v,g,be,t,c,k);N=narrow(S,c,t)
    for w,s in c['sl']:
        f=lambda y:y[s];y,P2,V2,*_=Q.write([f(S)],f(p),f(u),f(k),f(v),f(g),f(be),f(t),[w],dict(w=f(a['w']),psi=f(a['psi']),U=f(a['U']),h=a['h'][:,s],a=a['a'][:,s]));P.C.const=None;nn=Q.enc(f(S),w,f(c['w']),Q.phase(f(t),f(c['psi'])))[0];e=int((y[0]!=M[s]).sum());print(f'{w} bit, {s.stop-s.start} heads: write = price102.write, values that differ {e}; first encode {int((nn!=N[s]).sum())}');assert e==0 and torch.equal(P2,Pn[s]) and torch.equal(V2,Vn[s]) and torch.equal(nn,N[s])
def ck_kv():
    import torch;torch.set_grad_enabled(False);Q,P,J=mods();P.tcodec();torch.manual_seed(1);X=((torch.randn(3,4,128,256)+.4*torch.randn(3,4,1,256))*(torch.randn(3,4,128,1)*.3).exp()).bfloat16()
    try: import hadapack as HP
    except ImportError: import engine98f as EF;HP=EF.HP
    assert torch.equal(HP.hadamard(256,torch.device('cpu')).float(),P.had(256,torch.empty(0)));print('rotation = the engine\'s hadamard: equal')
    for r in 'KV':
        ks=[('g',i,r,0) for i in range(3)];y=J['enc'](X,r,ks);w=J['direct'](X,r,ks);x3=kv3(X.float(),r).bfloat16();z=J['enc'](x3,r,ks,J['slope1f']).float();d=2 if r=='K' else 3;c=lambda q:q.float()-q.float().mean(d,keepdim=True);print(r,'signed code (joint115.enc) against kvarn.signed on a block: values that differ',int((y!=w).sum()),f'| 3 -> 2 with slope one: slope {float((c(z)*c(x3)).sum()/c(x3).square().sum()):.4f}, relative error {float((z-x3.float()).norm()/x3.float().norm()):.3f}, plain {float((J["enc"](x3,r,ks).float()-x3.float()).norm()/x3.float().norm()):.3f}');assert float((y.float()-w.float()).norm()/w.float().norm())<1e-3
def ck_kern(): import torch;torch.set_grad_enabled(False);kernels(torch.device('cpu'),[2,3,4,6,8,2,3,2],3,4,shim='cpu')
def ck_tiny():
    import torch,grad194 as G;from transformers import AutoConfig,AutoModelForCausalLM as M
    c=AutoConfig.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');c=getattr(c,'text_config',c);c.hidden_size=c.intermediate_size=64;c.head_dim=256;c.num_attention_heads=8;c.num_key_value_heads=4;torch.manual_seed(0);m0=M.from_config(c,dtype=torch.float32);G.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k:m0);G.dev='cpu';X=[t for t in json.load(open(Q6.TX)) if t['gap']==300 and t['rep']!=t['ask']][:2];Q6.TX='/tmp/x137b.json';json.dump(X,open(Q6.TX,'w'));MO['only']=(17,);o='/tmp/tiny137b.npz';run(o,1,True);assert wiring(m0,X[0])<1e-4;z=dict(np.load(o));print('relative state error in layer 17, HX1017 / DB7',z['serr'][:,:,17].round(4).tolist());assert (z['serr'][:,:,17]>0).all() and z['lp'].shape==(2,len(CELL),7) and np.isfinite(z['lp']).all();d=z['lp'];i=CELL.index;print('each memory moves the log-probabilities by',{x:f'{abs(d[:,i(x)]-d[:,0]).max():.1e}' for x in CELL[1:]});assert all(abs(d[:,i(x)]-d[:,0]).max()>0 for x in CELL[1:]);read(z,True)
def wiring(m,t,p=60):
    """the state a codec run leaves in layer 17 against price102.write on its recorded inputs, one head at a time from the plan files (few writes: batch size changes the last digit of a sum, and closed loops part after the first code this flips)"""
    import torch;Q=mods()[0];go(m,[t['ids'][:p]]*2,P=[p]*2,S={},C={},kinds=['H','D'],rec=17);R=[y.clone() for y in MO['recd'][:4]];So=MO['S'][17];U=np.load(A+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0][17][...,:8];w=0.
    for r,n in enumerate('HD'):
        a=MO['plan'].p[n]
        for h in (0,7,12,28,31):
            k,v,g,be=(y[:,r*32+h:r*32+h+1] for y in R);S=torch.zeros(1,128,128);b=int(a['b'][17][h]);f=lambda y:torch.tensor(y,dtype=torch.float32)[None];c=dict(w=f(a['w'][17][h]),U=f(U[h]),psi=Q.psi32(17,'cpu')[h:h+1],h=f(a['h'][17][h])[None],a=torch.zeros(1,1,3));P=V=torch.zeros(1,8,128)
            for i in range(KV0): S=g[i]*S;S=S+be[i]*k[i][:,:,None]*(v[i]-(k[i][:,None]@S)[:,0])[:,None]
            M=Q.enc(S,b,c['w'],Q.phase(torch.tensor([0]),c['psi']) if b==2 else None)[0]
            for i in range(KV0,p): X,P,V,*_=Q.write([M],P,V,k[i],v[i],g[i],be[i],torch.tensor([i-KV0+1]),[b],c);M=X[0]
            e=float((M+P.transpose(1,2)@V-So[r,h][None]).norm()/So[r,h].norm());w=max(w,e);print('  ',n,'head',h,b,'bit',f'{e:.1e}')
    print('state of a codec run against price102.write alone, 5 heads x 2 plans x',p-KV0,f'writes: largest relative difference {w:.1e}','PASS' if w<1e-4 else 'FAIL')
    return w
def ck_read():
    def fake(st,fa,I,Ic=0.,ns=.05,sd=0):
        r=np.random.default_rng(sd);n=128;s=np.repeat(np.arange(64),2);lp=np.zeros((n,10,7));e=np.exp(r.normal(0,.2,n));L=dict(E3=0,EF=fa,EC=.1,H3=st,HF=st+fa+I,HC=st+.1+Ic,D3=st,DF=st+fa+I,DC=st+.1+Ic,Ex=-.05);nz=np.repeat(r.normal(0,.3,64),2)
        for k,c in enumerate(CELL): lp[:,k,0]=5+nz-L[c]*e+r.normal(0,ns,n)
        return dict(lp=lp,am=np.ones((n,10),int),cur=np.ones(n,int),scene=s,gap=np.where(s<32,300,1500),cells=CELL,serr=np.zeros((n,2,24)),kerr=np.zeros((n,2,16)),c0=np.full(n,128))
    for nm,a,w in(('stand in',(.5,1.,.5),'JOINT'),('additive',(.5,1.,0.),'NIL'),('state loses nothing',(0.,1.,.5),'NIL'),('the control has it too',(.5,1.,.5,.5),'NIL'),('8 %, noisy',(.5,1.,.12,0.,.12),'OPEN')): v=read(fake(*a),nm!='stand in');print(nm,v,'PASS' if v[0]==w else 'FAIL');assert v[0]==w
if __name__=='__main__':
    m=sys.argv[1]
    if m=='run': run(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 10**6)
    elif m=='read': read(dict(np.load(sys.argv[2])))
    elif m=='check':
        for p in sys.argv[2:] or ['write','kv','kern','read','tiny']: t=time.time();a=sys.argv;sys.argv=a[:1];globals()['ck_'+p]();sys.argv=a;print(f'check {p} ok, {time.time()-t:.0f} s',flush=True)
    else: sys.exit('mode?')
