"""price179h.py (step 179) = price164h.py (price of each of the 64 KV units = 8 attention layers x K, V x 4 heads, and of every state head) under the common KV code and the short window of win179.py. price164h.py's text is run up to where it starts price103.py, then the changes below are laid on top (each place must occur exactly once); neither file is edited
CODE   'KIVI179': rotated KIVI min / max, groups of 128, at 4, 3, 2 bit = win179.code; one width down 4 > 3, 3 > 2 from what is stored = win179.lowered (called, not copied); 4 > 2 = both in turn
KVSIGN 0 | 1: basis H or D H, D = win179.pattern(group of the text, attention layer, K or V), on q, K, V and the output
WINDOW query p reads what is stored at n = p cached tokens: K below 128 (p // 128), V below p - 128 coded, the rest exact; a prompt query of the piece that starts at a: K below a, V below a - 128 (win179.sdpa). So V's edge moves with every query and one V token is read exact by some queries of a piece and coded by later ones: satt9
CUT AT s (first token read under the new width, as before): stored at n = s, so converted: K j < s, V j < s - 128 (old window: s - 256 for both). Coded at the new width at once: K blocks written at n = s + 128, ..; V token j at n = j + 129
  parts of the horizon by write time: K a block, V now a TOKEN. kv_IW stays one inner product a group of 128 tokens (V: 128 writes). kv_bytes: 128 (n // 128) tokens = the ledger of win179 (a layer's K or V, 4 heads)
STATE  0: state heads are not priced (no st_* in the file) and the 26 GB of adjoints at 6 rows are not kept; the scan's gradients are the same. Why it may be left out: moving the reference KV from 3 to 4 bit moved the state prices less than another draw of the labels did (p103 against p164h at s = 6,144, same 32 texts: r .991 / .989 at 3 and 4 bit). 1 (default): as price164h
Arguments and environment of price164h.py; also   codec   CPU test (container)   |   check FILE.npz   the smoke's check"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);os.environ.setdefault('KVC','KIVI179')
import win179 as W9
SIGN,STATE=int(os.environ.get('KVSIGN') or 0),int(os.environ.get('STATE') or 1);assert SIGN in(0,1) and STATE in(0,1)
t=open(os.path.join(HERE,'price164h.py')).read();END="g=globals();n_=g['__name__']";assert t.count(END)==1;n_=__name__;exec(compile(t[:t.index(END)],'price164h(179)','exec'),globals())      # -> s = price103's text with a head axis, rep()
rep("KVC in('KIVI','KVARN','OURS')","KVC=='KIVI179'")
# ---- window
rep("a//128*128-128) for a,b in zip(c,c[1:])]","a//128*128) for a,b in zip(c,c[1:])]")
rep("t=128*max(0,a//128-(2 if a<L else 1));x=kv[:,b:b+1,:,:e].clone();x[:,:,:,:t]+=of[:,b:b+1,:,:t];","x=stored(kv[:,b:b+1,:,:e],of[:,b:b+1],a,e,a<L);")
rep("satt(q[b:b+1,:,a:e],x[0],x[1],M,scaling)","satt9(q[b:b+1,:,a:e],*x,M,scaling)")
rep("""x=kv[:,:,:,:P+b].clone();x[:,:,:,:P+tg]+=of[:,:,:,:P+tg]
        for (ro,r),e in (C.inj.get(('KV',li)) or {}).items(): n=min(P+tg,e.shape[1]);x[ro,r,:,:n]+=e[:,:n].to(x)
""","""of=of[:,:,:,:P+b]
        for (ro,r),e in (C.inj.get(('KV',li)) or {}).items(): n=min(P+b,e.shape[1]);of=of.clone();of[ro,r,:,:n]+=e[:,:n].to(of)
        x=stored(kv[:,:,:,:P+b],of,P+a,P+b)
""")
rep("return x,((j[None]<=p[:,None])[None]&(j>=C.first[:,None])[:,None])[:,None]","return *x,((j[None]<=p[:,None])[None]&(j>=C.first[:,None])[:,None])[:,None]")
rep("satt(q[:,:,a:b],*AttW.mix(kv,of,li,a,b,t)[0].unbind(0),AttW.mix(kv,of,li,a,b,t)[1],sc)","satt9(q[:,:,a:b],*AttW.mix(kv,of,li,a,b,t),sc)")
rep("m=P+HOR-256;","m=P+HOR-128;")
rep("x,M=AttW.mix(kv,of,ctx.li,a,b,t)","*x,lo,M=AttW.mix(kv,of,ctx.li,a,b,t)")
rep("for y in(q[:,:,a:b],x[0],x[1])];o=satt(*z,M,ctx.sc)","for y in(q[:,:,a:b],*x)];o=satt9(*z,lo,M,ctx.sc)")
rep("dx[r,:,:,:b]+=gr[1+r][:,:,P:];gp[part(a),r,:,:,:P+t]+=gr[1+r][:,:,:P+t]","dx[r,:,:,:b]+=gr[1+r][:,:,P:];e=(P+t,lo)[r];gp[part(a),r,:,:,:e]+=gr[1+r][:,:,:e]\n            gp[part(a),1,:,:,lo:lo+gr[3].shape[2]]+=gr[3]")
rep("def np_():",'''def stored(kv,of,a,b,prompt=False):
    """queries a .. b - 1 (inside one piece of 128) over tokens 0 .. b - 1 -> K, V with their codes where EVERY query reads them; codes minus exact of the V tokens lo .. b - 130, which only the queries from j + 129 on read coded; lo"""
    x=kv.clone();t,lo=a//128*128,max(0,a-128);x[0,:,:,:t]+=of[0,:,:,:t];x[1,:,:,:lo]+=of[1,:,:,:lo];return x[0],x[1],of[1,:,:,lo:lo if prompt else max(lo,b-129)],lo
def satt9(q,Kx,Vx,R,lo,M,sc):
    r=q.shape[1]//Kx.shape[1];f=lambda x:x.repeat_interleave(r,1);A=torch.softmax((q@f(Kx).transpose(2,3)*sc).masked_fill(~M,-torch.inf),-1);o=A@f(Vx);n=R.shape[2]
    return o+(A[...,lo:lo+n]*torch.ones(A.shape[2],n,device=A.device,dtype=A.dtype).tril(-1))@f(R) if n else o
def flips(li,like):
    X=[C.X[i] for i,_ in C.rows] if C.mode=='win' else C.X;return [torch.stack([W9.pattern(x.get('group') or x['rid'],li,o) for x in X])[:,None,None].to(like) for o in 'KV'] if SIGN else (1.,1.)
def np_():''')
rep("H=had(q.shape[-1],q);q,k,v=q@H,k@H,v@H;li=C.ia[mod.layer_idx]","H=had(q.shape[-1],q);li=C.ia[mod.layer_idx];dk,dv=flips(li,q);q,k,v=(q*dk)@H,(k*dk)@H,(v*dv)@H")
rep("return (o@H.T).transpose(1,2)","return ((o@H.T)*dv).transpose(1,2)")
# ---- which entries are converted, when the others are written
rep("old=(j<P-256);","");rep(";q=torch.tensor([part(i*128-P+256) for i in range(n//128)],device=dev)\n    for ro,role in enumerate('KV'):\n","\n    for ro,role in enumerate('KV'):\n        old=j<P-(0 if role=='K' else 128);q=torch.tensor([part((i//128*128+128 if role=='K' else i+129)-P) for i in range(n)],device=dev)\n")
rep("(w*og).sum(-1)","(s*old).sum(-1)");rep("(w*(~og&(q==k))).sum(-1)","(s*(~old&(q==k))).sum(-1)")
rep("(128*(n//128-1)-(128 if KVC=='KVARN' else 0))*1024","128*(n//128)*1024")
# ---- STATE = 0
rep("Lw=torch.empty(T+1,*L.shape,device=L.device,dtype=L.dtype)","Lw=torch.empty(T+1,*L.shape,device=L.device,dtype=L.dtype) if STATE else {}")
rep("    if C.only and j not in C.only: return\n","    if not STATE or C.only and j not in C.only: return\n")
rep("float(np.nanmax(np.abs(a-b))/np.nanmax(np.abs(a))) if C.rows else 0.","float(np.nanmax(np.abs(a-b))/np.nanmax(np.abs(a))) if C.rows and STATE else 0.")
rep("for k in o[0]},rids=","for k in o[0] if STATE or k[:3]!='st_'},rids=");rep("kvc=KVC,kv_heads=HK,","kvc=KVC,kvsign=SIGN,window='K n % 128, V 128',kv_heads=HK,")
def FQ(x,role,w): return mm(x,role,w)      # = drv3.fq, the engine's packed arithmetic (codec() checks it bit for bit)
W9.g={'FQ':FQ}
def ourc9(x,role,a,b,li=None):
    """[rows, heads, n, D], stored at a bit (16 = exact) -> what is stored at b bit"""
    if a==b or b>=16: return x
    x=x.bfloat16()
    if a>=16: return on4(W9.code,x,role,b)
    for w in range(a-1,b-1,-1): x=on4(W9.lowered,x,role,w)
    return x
def check(f):
    z=np.load(f);k=z['kv_S1'];r=z['kv_S1r'].sum(-1);v=np.isfinite(k).all((2,3,4,5));assert k.shape[2:]==(8,2,4,5) and str(z['kvc'])=='KIVI179' and int(z['kref'])==4 and v.any() and (k[v][...,3:]==0).all() and (z['kv_I'][v][...,:3,:].sum(-1)>0).all();e=np.abs(k-r)[v].max()/np.abs(k[v]).max();assert e<1e-4,e
    print('KVSIGN',int(z['kvsign']),'shapes, zero change, KV by write = by read',f'{e:.1e}','state priced','st_I' in z.files,'| kv_I a unit, mean over texts and times, K then V: 3>2 / 4>3 / 4>2',np.nanmean(z['kv_I'].sum(-1)[v],(0,1,3)).round(5)[:,:3].tolist(),'\nP179H CHECK PASS')
def codec():
    """CPU. Every expected value comes from ref179.py (one token after the other) or from plain autograd, not from the functions under test"""
    global HOR,PB,SS,SIGN,STATE,KREF
    import ref179,types as ty,engine93hq as EQ;EQ.G=128;EQ.HP.p80()['G']=128;torch.manual_seed(0);G.dev='cpu';R=torch.randn;D=256;X_=os.path.join(HERE,'..','..');import math;ns=dict(torch=torch,_HM={},math=math);grab(os.path.join(X_,'E-0093/code/hyb93hp.py'),['hadamard'],ns);H=had(D,torch.ones(1));assert torch.equal(ns['hadamard'](D,'cpu').float(),H);d3=dict(torch=torch,Q=EQ);grab(os.path.join(X_,'E-0195/code/drv3.py'),['fq'],d3)
    big=lambda *z:((R(*z)+.4*R(*z[:-2],1,D))*(R(*z[:-1],1)*.3).exp()*(R(*z[:-2],1,D)*.4).exp());x=big(2,4,768,D).bfloat16();T=lambda y,o:y.transpose(-1,-2) if o=='K' else y;blk=lambda f,y,o,w:T(f(T(y.unflatten(2,(-1,128)),o).contiguous(),w),o).flatten(2,3)      # ref179's functions on every block
    for o in 'KV':
        new={w:ourc9(x,o,16,w) for w in(4,3,2)};W9.g={'FQ':d3['fq']}
        for w in(4,3,2): assert torch.equal(new[w],blk(ref179.mm,x,o,w)) and torch.equal(new[w],on4(W9.code,x,o,w)) and torch.equal(mm(x[0],o,w),d3['fq'](x[0],o,w)),(o,w)
        for a in(4,3):
            y=new[a];z=blk(ref179.shift,y,o,a-1);W9.g={'FQ':d3['fq']};u=on4(W9.lowered,y,o,a-1);W9.g={'FQ':FQ};assert torch.equal(ourc9(y,o,a,a-1),z) and torch.equal(u,z),(o,a)
        assert torch.equal(ourc9(new[4],o,4,2),blk(ref179.shift,blk(ref179.shift,new[4],o,3),o,2)) and all(torch.equal(ourc9(new[a],o,a,a),new[a]) for a in(3,4));e=lambda y,b=x:round(float((y.float()-b.float()).square().sum()/b.float().square().sum()),4)
        print(o,'codes 4 3 2 and 4>3, 3>2, 4>2 = win179 with the engine\'s packed codec = ref179, bit for bit PASS; squared error of 4, 3 after 4, 2 after both, fresh 3, fresh 2:',e(new[4]),e(ourc9(new[4],o,4,3)),e(ourc9(new[4],o,4,2)),e(new[3]),e(new[2]),flush=True)
    # the whole attention path: 2 texts, prompts of 100 and 130 tokens, cuts at 384 and 512, horizon 256
    HOR,PB,SS,KREF=256,(0,64,128,256),[384,512],4;L=(100,130);N=768;C.ia={3:0,7:1};mod=ty.SimpleNamespace(layer_idx=7);C.X=[dict(rid=f'r{i}',group=f'g{i}',prompt_ids=[0]*L[i],hist=[0]*(N+1-L[i])) for i in(0,1)];C.plen=list(L);sc=D**-.5;C.inj={};C.frz=False;C.rows=[(i,s_) for i in(0,1) for s_ in SS];P=C.Sx=512;nr=len(C.rows);first=C.first=torch.tensor([P-s_ for _,s_ in C.rows]);rel=lambda a,b:float((a-b).abs().max()/b.abs().max());f2=lambda y:y.repeat_interleave(2,-3)
    for SIGN in(0,1):
        q,k,v=R(2,8,N,D)*2,big(2,4,N,D),big(2,4,N,D)*.5;C.mode='full';C.KV={};full=attn(mod,q,k,v,None,scaling=sc)[0].transpose(1,2);dg={(i,o):W9.pattern(f'g{i}',1,o) if SIGN else torch.ones(D) for i in(0,1) for o in 'KV'};rot={(i,o):((k if o=='K' else v)[i]*dg[i,o])@H for i in(0,1) for o in 'KV'};ref=lambda i,o,n,w=4:ref179.Ref(None,dict(meta=dict(j='SPs',kvw=w),prompt_ids=[0]*n),1,7,o,rot[i,o][:,:n].bfloat16());diff=lambda i,o,Z:torch.where(Z.c[...,None],Z.V.float()-Z.E.float(),0.);want=torch.zeros_like(full)
        for i in(0,1):      # every query alone over what ref179 has stored; back in the plain basis, so that the signs are checked too
            Z={o:ref(i,o,L[i]) for o in 'KV'}
            for p in range(N):
                c=p//128*128
                if p<L[i]: A={o:diff(i,o,ref(i,o,c)) for o in 'KV'} if c==p and p else A if p%128 or p else {}
                else:
                    if p>L[i]: [Z[o].step(rot[i,o][:,p-1].bfloat16()) for o in 'KV']
                    A={o:diff(i,o,Z[o]) for o in 'KV'}
                y={o:(k if o=='K' else v)[i,:,:p+1].clone() for o in 'KV'}
                for o,e in A.items(): y[o][:,:e.shape[1]]+=(e@H.T)*dg[i,o]
                want[i,:,p]=(torch.softmax(q[i,:,p:p+1]@f2(y['K']).transpose(1,2)*sc,-1)@f2(y['V']))[:,0]
        e1=rel(full,want);C.past={}
        for l_,z in C.KV.items(): C.past[l_]=[torch.stack([torch.cat([torch.zeros(2,4,P-s_,D),y[:,i,:,:s_]],2) for i,s_ in C.rows],1) for y in z]
        cut=lambda y:torch.stack([y[i,:,s_:s_+HOR] for i,s_ in C.rows]).requires_grad_();qw,kw,vw=cut(q),cut(k),cut(v);C.mode='win';na=2;z=lambda *a:torch.zeros(nr,na,2,HK,len(CHG),*a,dtype=torch.float64);C.kv=dict(G=z(2),I=z(2),IW=z(2),S1w=z(1+np_()),S1r=z(np_()));C.cap={('KV',1,ro,r,ic):None for ro in(0,1) for r in range(nr) for ic in range(5)}
        o=attn(mod,qw,kw,vw,None,scaling=sc)[0].transpose(1,2);e2=rel(o.detach(),torch.stack([full[i,:,s_:s_+HOR] for i,s_ in C.rows]));u=R(o.shape);J=lambda y:(u*torch.tanh(y)).sum();g1=torch.autograd.grad(J(o),(qw,kw,vw));T_=C.kv
        # plain autograd: a leaf for every stored entry and part of the read time
        dq,dv_=(torch.stack([dg[i,o_] for i,_ in C.rows])[:,None,None] for o_ in 'KV');off=torch.cat([C.past[1][1],offs(torch.stack([(kw*dq)@H,(vw*dv_)@H]).detach(),first*0-999)],3);st=torch.zeros(np_(),2,nr,4,P+HOR,D,requires_grad=True);xx=torch.cat([C.past[1][0],torch.stack([(kw*dq)@H,(vw*dv_)@H])],3);Q_=(qw*dq)@H;pl=[]
        for t_ in range(HOR):
            p=P+t_;j=torch.arange(p+1);y=[xx[ro,:,:,:p+1]+(off[ro]+st[part(t_),ro])[:,:,:p+1]*(j<(p//128*128 if ro==0 else p-128))[:,None] for ro in(0,1)];pl.append(torch.softmax((Q_[:,:,t_:t_+1]@f2(y[0]).transpose(2,3)*sc).masked_fill((j<first[:,None])[:,None,None],-torch.inf),-1)@f2(y[1]))
        pl=(torch.cat(pl,2)@H.T)*dv_;g2=torch.autograd.grad(J(pl),(qw,kw,vw,st));e3=[rel(o.detach(),pl.detach())]+[rel(a,b) for a,b in zip(g1,g2)];m=P+HOR-128;e4=max(rel(C.cap['KV',1,ro,r,0][0],g2[3][:,ro,r,:,:m]) for ro in(0,1) for r in range(nr))
        print(f'KVSIGN {SIGN}: exact pass over prompt and text against single queries over ref179 {e1:.1e}; window = that pass {e2:.1e}; window against plain autograd: output, dq, dK, dV',[f'{a:.0e}' for a in e3],f'stored entries by read part {e4:.0e}',flush=True);assert max(e1,e2,e4,*e3)<2e-4
        # errors: ref179 lowered at n = s against ref179 left alone, up to the last state a query reads
        worst=0.
        for r,(i,s_) in enumerate(C.rows):
            for ro,o_ in enumerate('KV'):
                for ic,(a,b) in enumerate(CHG):
                    A,B=ref(i,o_,s_,a),ref(i,o_,s_,a);gp,e=C.cap['KV',1,ro,r,ic]
                    for w in range(a-1,b-1,-1):
                        for h in range(4): B.low(h,w);B.w[h]=w
                    if (a,b)==(3,2) or ic>2 or r==0:
                        for n in range(s_,s_+HOR-1): y=rot[i,o_][:,n].bfloat16();A.step(y);B.step(y)
                    n=A.n;m_=n//128*128 if o_=='K' else max(0,n-128);d=B.V.float()-A.V.float();assert torch.equal(e[:,P-s_:P-s_+m_],d[:,:m_]) and not d[:,m_:].any() and not e[:,:P-s_].any(),('error',r,o_,a,b,int((e[:,P-s_:P-s_+m_]!=d[:,:m_]).sum()))
                    pe=(gp.double()*e.double()).sum(-1);s0=P if o_=='K' else P-128;wt=torch.arange(m);wt=(wt//128*128+128 if o_=='K' else wt+129)-P;c=pe.sum(0);t9=[c[:,:s0].sum(-1)]+[(c*((wt>=x0)&(wt<x1)&(torch.arange(m)>=s0))).sum(-1) for x0,x1 in zip(PB,PB[1:-1]+(1<<30,))];g9=(gp.double().sum(0)*e.double())**2
                    for nm,V_ in(('S1w',torch.stack(t9,-1)),('S1r',pe.sum(-1).T),('G',torch.stack([g9[:,:s0].sum((1,2)),g9[:,s0:].sum((1,2))],-1)),('I',torch.stack([(c[:,:s0]**2).sum(-1),(c[:,s0:]**2).sum(-1)],-1))):
                        W_=T_[nm][r,1,ro,:,ic]
                        if ic>2: assert not W_.any() and not V_.any();continue
                        worst=max(worst,float((W_-V_).abs().max()/V_.abs().max()),float((W_.sum(0)-V_.sum(0)).abs().max()/V_.sum(0).abs().max()))
        print('  errors of all 5 changes = ref179 lowered at the cut minus ref179 left alone, bit for bit; 3>3 and 4>4 exactly 0; S1 by write and read part, G, I of a head, and heads summed = the layer:',f'{worst:.1e}',flush=True);assert worst<1e-5
        for ro,r,h,ic in((0,1,2,0),(1,0,1,1),(1,3,3,2)):      # one head's error put in: central difference
            e=C.cap['KV',1,ro,r,ic][1].clone();e[[a for a in range(4) if a!=h]]=0;d=[]
            for eps in(.03,-.03): C.inj={('KV',1):{(ro,r):eps*e}};d.append(float(J(attn(mod,qw,kw,vw,None,scaling=sc)[0].transpose(1,2).detach().double())))
            C.inj={};s1=float(T_['S1w'][r,1,ro,h,ic].sum());print('  one head',"KV"[ro],CHG[ic],f'S1 {s1:+.4e}, central difference {(d[0]-d[1])/.06:+.4e}');assert abs((d[0]-d[1])/.06/s1-1)<.05
        C.cap=None
    # STATE = 0: the scan's gradients stay
    HOR,PB=64,(0,8,16,40,64);n,Ts=32,64;kk=R(Ts,n,K);kk=kk/kk.norm(dim=-1,keepdim=True);y=[a.requires_grad_() for a in(R(Ts,n,K)/K**.5,kk,R(Ts,n,V),.85+.15*torch.rand(Ts,n),torch.rand(Ts,n))];S=R(n,K,V)*.2;C.const=Q.rand_const('cpu');C.tt=torch.tensor([300]);z=lambda *a:torch.zeros(1,24,32,5,*a,dtype=torch.float64);C.inj={};gr=[]
    for STATE in(1,0): C.st=dict(G=z(2),I=z(2),S1w=z(5),S1r=z(4));gr.append(torch.autograd.grad(torch.tanh(ScanW.apply(*y,S,5)).sum(),y));assert bool(C.st['G'].any())==bool(STATE)
    assert all(torch.equal(a,b) for a,b in zip(*gr));print('STATE 0: gradients of the state scan the same, nothing priced\nprice179h CODEC PASS')
i=s.rindex("if __name__=='__main__'");exec(compile(s[:i],'price103(179h)','exec'),globals());ourc=ourc9      # price103's text is run last, so its own ourc has to give way
if n_=='__main__': check(sys.argv[2]) if sys.argv[1]=='check' else main()
