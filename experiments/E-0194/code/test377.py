"""test377.py [held | cut | kern5 | kern17 | model | all] (CPU, container aqrl_e187; each part under 2 minutes; kern needs the engine's own E-0187/codeq, E-0187/code, E-0190, E-0191/code on PYTHONPATH where a node has an older tree): hy377.py's scheduled codecs. No checkpoint, no GPU.
held   a schedule that never cuts: every arm of hy377 in one batch against the held-width rows of hy373.py in one batch, 20 writes, both rules, all heads at 8 6 4 3 2 bit in turn: reads, matrices, queues bit for bit. P = n; Q = n, 2 bit d; D = r, 2 bit d; N = r, 2 bit n; O = r. R at 2 bit against r with hy373's phase put to 0: bit for bit, and not equal with the phase on
cut    all heads 8 > w at one token: rows before it = the uncut run bit for bit; the matrix right after = hy373.enc of the matrix before (alone, held width, phase of the stored codes); 12 more writes = hy373.Layer started from there. Then a mixed schedule (heads of one layer cut at different tokens, two steps, 3 heads never): every head = the same head in a run where ALL heads take its path: no head feels another
kern5, kern17   arms O, X (mode 2) and the dithered code without RSR (mode 1) with widths mixed over the 32 heads against the engine's kernel text kern207.py run on the CPU (test373.py's bench), X with its constants U8z .. U2z, layer 5 | 17; control: X without its correction
model  a tiny random Qwen3.5 through hy373.text with the scheduled layers: exact row = the model's own forward, rows = the uncut row up to the first cut, duplicate equal"""
import os,sys,time,numpy as np,torch
import hy373 as Y,hy377 as Z
torch.set_grad_enabled(False);H,K,V=32,128,128;chk=Y.chk;CPU=torch.device('cpu')
def data(n,seed=0):
    g=torch.Generator().manual_seed(seed);R=lambda *s:torch.randn(*s,generator=g);w=.5+torch.rand(H,K,generator=g);S=(R(1,H,K,6)@R(1,H,6,V))*.3+R(1,H,K,V)*.2;U=R(H,K,8)*.2
    return w,S,U,[(R(1,1,16,K).bfloat16(),R(1,1,16,K).bfloat16(),R(1,1,H,V).bfloat16()*.5,torch.log(1-.1*torch.rand(1,1,H,generator=g)),torch.rand(1,1,H,generator=g).bfloat16()) for _ in range(n)]
orig=lambda q,k,v,g,beta,initial_state,output_final_state:Y.ref_rule(q,k,v,g,beta,initial_state)
def go(L,y): n=1+sum(g.n for g in L.G);return L.step(orig,*(z.expand(n,*z.shape[1:]) for z in y),{})[:,0]
def new(names,cuts,w0,w,S,U,N,law=None): Z.CUR.cuts=cuts;Z.CUR.w0=w0;Z.CUR.N=N;Z.CUR.law=law;return Z.Layer(0,S,Z.groups(['exact']+names,CPU),w,U,1000)
def at(L,n): i,g=next((i,g) for i,g in enumerate(L.G) if n in g.names);r=g.names.index(n);return L.M[i][r],(None if L.P[i] is None else L.P[i][r]),(None if L.Q[i] is None else L.Q[i][r]),1+sum(x.n for x in L.G[:i])+r
same=lambda a,b:all((x is None and y is None) or torch.equal(x,y) for x,y in zip(a,b))
BASE=[f'{c}/{r}' for r in '19' for c in 'PQDNRO']+['U/1','N/1+']
def held():
    w,S,U,y=data(20)
    for b in Y.W:
        two=b==2;old=lambda n:{'P':'n','U':'n','Q':'d' if two else 'n','D':'d' if two else 'r','N':'n' if two else 'r','O':'r','R':'r'}[n[0]]+f'{b}/{n[2]}';L=new(BASE,[],b,w,S,U,20);A=['exact']+sorted({old(n) for n in BASE});M=Y.Layer(0,S,Y.groups(A,CPU),w,U,1000,None);ph=Y.phase;M0=None
        if two: Y.phase=lambda t,p:torch.zeros(p.shape);M0=Y.Layer(0,S,Y.groups(['exact','r2/1','r2/9'],CPU),w,U,1000,None);Y.phase=ph
        bad=[];off=0
        for t in range(20):
            a,c=go(L,y[t]),go(M,y[t])
            if M0: Y.phase=lambda t,p:torch.zeros(p.shape);c0=go(M0,y[t]);Y.phase=ph
            for n in BASE:
                R,D=(M0,c0) if two and n[0]=='R' else (M,c);p,q=at(L,n),at(R,old(n));ok=same(p[:3],q[:3]) and torch.equal(a[p[3]],D[q[3]]);ok or bad.append((n,t))
                if two and n[0]=='R': off+=int(not torch.equal(p[0],at(M,old(n))[0]))
        chk(not bad and (not two or off>0),f'{b} bit held, 20 writes, {len(BASE)} rows = hy373 bit for bit {bad[:4]}'+(f'; R = r with phase 0, other than r with its phase at {off} of 40 row-writes' if two else ''))
    print('HELD PASS')
def cut():
    w,S,U,y=data(26,1);p=1000
    for b,tc in((2,5),(3,9),(4,13)):
        L=new(BASE,[[p+tc,[[b,list(range(H))]]]],8,w,S,U,26);F=new(BASE,[],8,w,S,U,26);ok=True
        for t in range(tc): a,c=go(L,y[t]),go(F,y[t]);ok&=torch.equal(a,c)
        ok&=all(same(at(L,n)[:3],at(F,n)[:3]) for n in BASE);X={n:at(F,n)[0] for n in BASE};old=lambda n:({'P':'n','Q':'d','D':'d','N':'n','O':'r'} if b==2 else dict(P='n',Q='n',D='r',N='r',O='r',R='r')).get(n[0]);nm=[n for n in BASE if old(n) and n!='N/1+'];g=Y.groups(['exact']+sorted({f'{old(n)}{b}/{n[2]}' for n in nm}),CPU);f1=int((L.t1-1)[...]);p9=int(F.ph[0])+(tc%9>0)
        go(L,y[tc]);R={};bad=[]      # the cut happens at the head of this write: rebuild it from the uncut matrix
        for n in nm:
            q=f'{old(n)}{b}/{n[2]}';one=Y.Grp(n[2],[q],CPU);e=Y.enc(X[n][None],w,one.qm,one.L,Y.phase(torch.tensor(f1 if n[2]=='1' else p9),Y.psi32(0,CPU)),None,None,torch.zeros(H,K,8))[0];M=Y.Layer(0,S,[one],w,U,p,None);M.M=[e.clone()];M.S0=None;R[n]=M
            if n[2]=='1': _,P_,Q_,_=at(F,n);M.P=[P_[None].clone()];M.Q=[Q_[None].clone()];M.t1=torch.tensor(f1+1)
            else: M.t9=torch.tensor(p9+1);M.n=0
        S0=F.S0
        def follow(t,O):
            for n in nm:
                M=R[n];M.S0=S0.clone();o=M.step(orig,*(z.expand(2,*z.shape[1:]) for z in y[t]),{})[1,0];z=at(L,n)
                if not(torch.equal(o,O[z[3]]) and torch.equal(M.M[0][0],z[0]) and (z[1] is None or torch.equal(M.P[0][0],z[1]))): bad.append((n,t))
        # the first write after the cut, again on a second run so that its reads are there too
        L=new(BASE,[[p+tc,[[b,list(range(H))]]]],8,w,S,U,26)
        for t in range(tc): go(L,y[t])
        for t in range(tc,min(26,tc+13)): follow(t,go(L,y[t]))
        u=at(L,'U/1');F2=new(BASE,[],8,w,S,U,26)
        for t in range(min(26,tc+13)): go(F2,y[t])
        chk(ok and not bad and same(u[:3],at(F2,'U/1')[:3]),f'all heads 8 > {b} bit after write {tc}: before = uncut, after = hy373 from its own encode of the uncut matrix, {min(26,tc+13)-tc} writes, {len(nm)} rows; row U untouched {bad[:4]}')
    law={v:np.random.default_rng(v).random((24,32,2)).astype(np.float32)*.6 for v in Y.W};path={h:[(3+h%4,(6,4,3,2)[h%4])]+([(12,2)] if h%4<3 and h%2 else []) for h in range(H-3)};path.update({h:[] for h in range(H-3,H)});N=BASE+['X/1'];ev={}
    for h,q in path.items():
        for t,v in q: ev.setdefault(p+t,{}).setdefault(v,[]).append(h)
    cuts=[[n,[[v,h] for v,h in e.items()]] for n,e in sorted(ev.items())];L=new(N,cuts,8,w,S,U,22,law);O=[go(L,y[t]) for t in range(22)];bad=[];left=0
    for q in sorted({tuple(v) for v in path.values()}):
        hs=[h for h in path if tuple(path[h])==q];F=new(N,[[p+t,[[v,list(range(H))]]] for t,v in q],8,w,S,U,22,law);G=[go(F,y[t]) for t in range(22)]
        for n in N:
            a,b=at(L,n),at(F,n)
            if not(torch.equal(a[0][hs],b[0][hs]) and all(torch.equal(o[a[3]][hs],g[a[3]][hs]) for o,g in zip(O,G))): bad.append((n,q))
    x,o=at(L,'X/1')[0],at(L,'O/1')[0];chk(not bad and not torch.equal(x,o) and torch.equal(at(L,'N/1')[0],at(L,'N/1+')[0]),f'mixed schedule, {len(cuts)} cut tokens, {len(N)} rows, 22 writes: each head = the run where all heads take its path; N/1+ = N/1; X is not O {bad[:4]}');print('CUT PASS')
def kern(layers=(5,17)):
    import test373 as T;law=Z.laws();MIX=T.MIX;t0=time.time();wd=torch.tensor(MIX)
    for LY in layers:
        T.LY=LY;psi=Y.psi32(LY,CPU);T.psi=psi;L,d=T.setup(3,3+LY);U=torch.randn(H,K,8,generator=torch.Generator().manual_seed(1))*.12;ut=torch.cat([U,(U*U).sum(-1,keepdim=True)],-1);ut=torch.stack([ut,ut]).contiguous();z=torch.zeros;bc=torch.stack([torch.tensor(law[v][LY][h]) for h,v in enumerate(MIX)])
        tt=torch.full((3,),37,dtype=torch.int32);mode=torch.tensor([1,2,2],dtype=torch.int32);at_=z(3,H,dtype=torch.int8);cs,st,S,YY,o=z(3,H,5),z(3,H,3),z(3,H,11,128),z(3,H,K,V),z(3*H,V,dtype=torch.bfloat16);kq=torch.full((3,H),8,dtype=torch.int32);co=z(9,H,3);co[8,:,1:]=bc
        # rows 0 (mode 1: no RSR, no constants = Q at 2 bit, P above), 1 = O, 2 = X. O needs constants 0, X its own: two launches of the same kernels, each on a copy of the stores
        G=Z.groups(['exact','Q/1','O/1','X/1'],CPU)[0];assert G.names==['Q/1','O/1','X/1'];two=(wd==2).expand(3,-1)[...,None,None];qm=torch.tensor([3. if v==2 else 2.**(v-1)-1 for v in MIX]).expand(3,-1)[...,None,None];rd,mx,ctl,ch=0.,z(3),[],[]
        for s in range(2):
            i1=T.TS.inputs(1,H,16,CPU,100+s);inp=tuple(x.repeat(3,*[1]*(x.dim()-1)).contiguous() for x in i1);y=[x.expand(3,*x.shape[1:]) for x in(i1[0].view(1,1,16,K),i1[1].view(1,1,16,K),i1[2].view(1,1,H,V),i1[3].view(1,1,H),i1[4].view(1,1,H))];ph=(tt-1)[:,None].expand(3,H);M=T.matrix(L,d,3,ph,1);P,Q=T.queue(d,3);d2={n:v.clone() for n,v in d.items()};oo=[]
            for D,c in((d,z(9,H,3)),(d2,co)):
                o_=torch.zeros_like(o)
                for fn,g,a,k in T.K7.launches(L,D,inp,o_,z(3,H,11,128),z(3,H,K,V),mode,at_,0,tt,LY,c,cs,Z.KAP,Z.TAU,ut,st,32.,1,T.PER,True,16,8,1,kq): fn[g](*a,**k)
                oo.append(o_)
            f=lambda nx,b:Z.each(M,P,Q,*y,L.w,two,qm,G.form,G.dith,G.rs2,psi,torch.tensor(int(tt[0])),G.a,U,b[:,0,None,None],b[:,1,None,None],nx);A,P1,Q1,O,ex=f(1,bc);A=G.rsr(A,ex,U);phn=tt[:,None].expand(3,H);B0,B1=T.matrix(L,d,3,phn,1),T.matrix(L,d2,3,phn,1);B=torch.stack([B0[0],B0[1],B1[2]])
            rel=lambda a,b:float(((a-b).abs()>2e-5*b.abs().amax((-1,-2),keepdim=True)).float().mean());mx=torch.maximum(mx,torch.tensor([rel(A[r],B[r]) for r in range(3)]));rd=max(rd,float((O-oo[0].view(3,H,V).float()).norm()/O.norm()));xw=[f'{rel(A[2][wd==v],B[2][wd==v]):.1e}' for v in Y.W];xh=max(rel(A[2][h],B[2][h]) for h in range(H));ctl.append(rel(A[1],B[2]));ch.append([rel(A[2][wd==v],A[1][wd==v]) for v in Y.W])
            for n in d: d[n][2]=d2[n][2]
            tt+=1
        chk(rd<4e-3 and float(mx.max())<2e-3 and min(ctl)>10*float(mx[2]),f'layer {LY}, widths mixed, 2 writes against kern207: reads {rd:.1e}; values on another level: no RSR {mx[0]:.1e}, O {mx[1]:.1e}, X {mx[2]:.1e} (last write by width 8 6 4 3 2 {xw}, worst head {xh:.1e}); control X against O {min(ctl):.1e}, by width 8 6 4 3 2 at the last write {[f"{q:.1e}" for q in ch[-1]]} ({time.time()-t0:.0f} s)')
    print('KERN PASS')
def model():
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    torch.manual_seed(0);c=Qwen3_5TextConfig(vocab_size=97,hidden_size=64,intermediate_size=64,num_hidden_layers=4,num_attention_heads=8,num_key_value_heads=2,head_dim=16,linear_num_key_heads=16,linear_num_value_heads=32,linear_key_head_dim=128,linear_value_head_dim=128,layer_types=['linear_attention']*3+['full_attention']);m=AutoModelForCausalLM.from_config(c,dtype=torch.bfloat16,attn_implementation='sdpa').eval();r=[x.layer_idx for x in Y.patch(m)];cn=Y.const();Z.CUR.law=Z.laws();A=['exact','P/1','O/1','X/1','N/1','N/1+','U/1','R/9','O/9'];G=Z.groups(A,CPU);arms=['exact']+[a for g in G for a in g.names]
    x=dict(prompt_ids=torch.randint(0,97,(40,)).tolist(),gen=torch.randint(0,97,(24,)).tolist(),cuts=[[46,[[6,list(range(0,50))],[2,[60,95]]]],[52,[[2,list(range(0,60,2))]]]],w0=8);kl,nll,top,ref,tm=Z.text(m,r,x,arms,G,cn,24,0,chk=20);i=arms.index;wb,seen=Z.widths(x,24);y=dict(x,cuts=[]);k2=Z.text(m,r,y,arms,G,cn,24,0,chk=20)[0]
    print('exact row against the own forward, KL: mean',float(ref.mean()),'largest',float(ref.max()),'| rows',{a:round(float(v),6) for a,v in zip(arms,kl.mean(1))},'| widths',seen,wb[[0,6,7,12,13,23]].round(3).tolist(),tm)
    chk(float(ref.abs().max())<2e-3 and bool(torch.isfinite(kl).all()) and torch.equal(kl[i('N/1')],kl[i('N/1+')]) and torch.equal(kl[:,:7],k2[:,:7]) and torch.equal(kl[i('U/1')],k2[i('U/1')]) and not torch.equal(kl[i('P/1'),7:],k2[i('P/1'),7:]) and wb[6]==8>wb[7],'exact row = own forward; every row = its uncut run up to the read of the write after the first cut; U never cut; duplicate equal');print('MODEL PASS')
if __name__=='__main__':
    p=sys.argv[1] if len(sys.argv)>1 else 'all'
    for n,f in dict(held=held,cut=cut,kern5=lambda:kern((5,)),kern17=lambda:kern((17,)),model=model).items():
        if p in(n,'all'): t=time.time();f();print(f'({n} {time.time()-t:.0f} s)',flush=True)
    print('TEST377',p,'PASS')
