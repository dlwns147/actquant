"""why163.py (step 163, after r2202): why both kernels stood 6.8e-4 from fp64 on the card and 7e-7 on the CPU. `cpu` through gs14cpu.sh, `cuda` through why163.sh (`dry` = its code on the CPU, FAIL on the two conditions about TF32 is right there) (below 3 min) -> last line 'why163 PASS' / 'FAIL'
 Claim: the window kernel both paths share (engine98t._attn_ring_t) runs its two dots at input_precision=ET.PREC = 'tf32' (engine98t's default E98T_ATT=tc): queries and softmax weights enter with 10 mantissa bits; the BF16 keys / values are exact in TF32. cpu163.py's twin of it computes in fp32.
 1 ring     same rows, same queries, one factor changed. cpu: twin with q, with p, with both rounded to TF32. cuda: the kernel at 'tf32' (as deployed), the kernel at 'ieee' (must fall below 2e-5, limit of gpu163.py unchanged), the TF32 twin, inputs rounded to nearest or cut (one must give the deployed kernel's output)
 2 round 0  folded kernel against fp64 on values NOT rounded to BF16 (4 / 3 bit too): below 2e-5 with the 'ieee' window = the 1.2e-3 is the BF16 digit the store rounds away
 3 signed   'window: stored = kvarn.signed' of BOTH stores; the same units coded / decoded eight at once and one by one"""
import os,sys,time,numpy as np,torch
torch.set_grad_enabled(False)
import cpu163 as T
LIM=2e-5;S=[[],[4],[3,3],[2],[4,3,2]]+[[int(x) for x in np.random.RandomState(2).choice([4,3,2],50)]]+[[4,3]*12]
rel=lambda x,y:float((x.double()-y.double()).norm()/y.double().norm().clamp_min(1e-300))
def tf(x,cut=False):
    """fp32 -> TF32 in fp32: nearest, ties away (cvt.rna.tf32) | cut"""
    i=x.float().contiguous().view(torch.int32);return ((i if cut else i+0x1000)&~0x1fff).view(torch.float32)
def twin(g,fq,fp):
    """_attn_ring_t line by line (tiles of 32 tokens, running maximum), fq / fp on the inputs of its two dots"""
    EF=g['EF']
    def ring(qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp):
        N=qf.shape[0];q=fq(qf).view(N,4,4,256);W=EF.W//nrp
        for r in range(N):
            for x in range(nrp):
                a0=int(done[r])+x*W;a1=min(int(lens[r])+1,a0+W);m=torch.full((4,4),float('-inf'),device=qf.device);l=torch.zeros_like(m);o=torch.zeros(4,4,256,device=qf.device)
                for t in range(a0,a1,32):
                    p=torch.arange(t,min(a1,t+32),device=qf.device)%EF.W;s=q[r]@Ly.wk[r][:,p].float().transpose(1,2)*sc;n=torch.maximum(m,s.amax(-1));u=(s-n[...,None]).exp();a=(m-n).exp();l=l*a+u.sum(-1);o=o*a[...,None]+fp(u)@Ly.wv[r][:,p].float();m=n
                for y,v in((MO,m),(LO,l),(OO,o)): y.view(N,4,nst,16,*y.shape[1:])[r,:,nsp+x,:4]=v
    return ring
def unrounded(g,i,role,r,n):
    """cpu163.exact with the 4 / 3 bit blocks as code x step + minimum in fp64, step in fp32 as the kernel has it"""
    import pkv163 as K;o=E0(g,i,role,r,n);st=g['J'].ov;a=st.li[i];Q=K.G['Q'];k=4 if role=='K' else 8
    for b in range(n):
        e=st.h[r,b];w=int(e[0])
        if w==2: continue
        c=st.C[role][a][st.ints(e[1:1+w])].reshape(w,4,-1,k).permute(1,2,0,3).flatten(2)[None].contiguous();m=st.S[role][a][int(e[5])].view(torch.bfloat16).reshape(1,2,4,-1,1 if role=='K' else 2);one=torch.full_like(m[:,0],2**w-1)
        q=Q.qunpack(c,one.contiguous(),torch.zeros_like(one),w).double().round();assert q.min()>=0 and q.max()<=2**w-1;mx,mn=m[:,0].float(),m[:,1].float();s=((mx-mn)*g['EF']._INV[w] if o.is_cuda else (mx-mn)/(2**w-1)).clamp_min(1e-10)
        L=q.shape[-1]//m.shape[-1];y=q*s.double().repeat_interleave(L,-1)+mn.double().repeat_interleave(L,-1);y=y[0].transpose(-1,-2) if role=='K' else y[0];z=o[:,b*128:b*128+128];d=rel(z,y);assert d<4e-3,(b,w,role,d);o[:,b*128:b*128+128]=y
    return o
E0=T.exact
def run(g0,g1,D,dev,name,ring,rnd='1',ex=None,layers=(3,31)):
    Ly,d,l=D;gn=torch.Generator(device=dev).manual_seed(11);os.environ['PKV163_ROUND']=rnd;out=[];at=[g['attend'] for g in(g0,g1)];ks=[g['KN']['ring'] for g in(g0,g1)]
    def rec(f,k): return lambda *a:(out.append((k,f(*a))),out[-1][1])[1]
    for g,k,f in((g0,0,at[0]),(g1,1,at[1])): g['attend']=rec(f,k);g['KN']['ring']=ring or g['KN']['ring']
    T.exact=ex or E0
    try: o=T.compare(g0,g1,Ly,d,l,gn,dev,layers=layers)
    finally:
        T.exact=E0;os.environ['PKV163_ROUND']='1'
        for g,f,k in zip((g0,g1),at,ks): g['attend']=f;g['KN']['ring']=k
    two=lambda x:2 in S[x[1]];mx=lambda c,w:max([x[c] for x in o if two(x)==w])
    print(f'[{name}] packed kernel against fp64: rows without signed blocks {mx(2,False):.1e}, with {mx(2,True):.1e} | BF16 path against fp64 on its values {mx(5,False):.1e}, {mx(5,True):.1e} | packed against BF16 path {mx(3,False):.1e}, {mx(3,True):.1e}\n    packed against fp64, layer {layers[0]}, row by row '+' '.join(f'{x[2]:.1e}' for x in o if x[0]==layers[0])+' | weight on the window '+' '.join(f'{1-x[6]:.2f}' for x in o if x[0]==layers[0]),flush=True)
    return o,[x for k,x in out if k==1]
def signed(g0,g1,dev):
    import pkv163 as K;gn=torch.Generator(device=dev).manual_seed(3);X=T.data(gn,1024,dev).view(4,8,128,256).transpose(0,1);ks=[('why',i) for i in range(8)];h=lambda n,x:f'{n} {int(x)}'
    for role in 'KV':
        Y=g0['enc'](X,role,ks);Y1=torch.cat([g0['enc'](X[i:i+1],role,ks[i:i+1]) for i in range(8)]);W=g0['direct'](X,role,ks);p,_=K.enc2(X,role,ks,False);p1=[K.enc2(X[i:i+1],role,ks[i:i+1],False)[0] for i in range(8)]
        print(f'[signed {role}] the present driver\'s coder, 8 units of 131,072 values: eight at once against one by one: values that differ {int((Y!=Y1).sum())} ({rel(Y,Y1):.1e}); against kvarn.signed {int((Y!=W).sum())} ({rel(Y,W):.1e}); one by one against kvarn.signed {int((Y1!=W).sum())}. Code words that differ (eight / one) {int((p[0]!=torch.cat([x[0] for x in p1])).sum())} of {p[0].numel()}, step / offset / scale words {int((p[1]!=torch.cat([x[1] for x in p1])).sum())} of {p[1].numel()}')
        st=g1['J'].ov;r=0;st.reset(r);A=T.ATT;st.put2(role,A,r,0,X,ks);a=st.get(role,A,r,0,1);b=torch.cat([st.get(role,[i],r,0,1) for i in A]);print(f'[signed {role}] SAME packed codes decoded for 8 layers at once against one layer at a time: values that differ {int((a!=b).sum())} of {a.numel()} ({rel(a,b):.1e}); at once against the BF16 values of the coder {int((a.reshape(Y.shape)!=Y).sum())}',flush=True)
        st.reset(r)
def main(dev):
    t=time.time();dry=dev=='dry';cu=dev=='cuda' or dry;dev='cpu' if dry else dev;ok=True
    if cu and not dry: v,g0,g1=T.codec(dev)
    else:
        T.shim();v,g0,g1=T.codec(dev)
        for g in(g0,g1): g['KN'].update(split=g['st_split'],ring=g['st_ring'],merge=g['st_merge'])
    ET=g1['ET'];assert g0['ET'] is ET;print(f'[engine] engine98t ATT {ET.CFG["ATT"]} -> precision of the window kernel: {ET.PREC}; E98T_ATT in the environment: {os.environ.get("E98T_ATT")}');P0=ET.PREC
    for n,g in(('BF16 store (present driver)',g0),('packed store',g1)): print(f'[signed] {n}: '+' | '.join(f'{k.split(":")[0]} {c} times, bit for bit {o}, largest relative error {e:.1e}' for k,(c,e,o) in sorted(g['J'].ck.items()) if 'window' in k and '=' in k))
    signed(g0,g1,dev);La=(3,31) if cu else (3,);D=T.filled(g0,g1,len(S),56,dev,S,(300,90,40));D=D[:3];I=lambda x:x;R=lambda *a,**k:run(g0,g1,D,dev,*a,layers=La,**k);w=lambda o,c:max(x[c] for x in o)
    if cu:
        o1,a=R('window kernel as deployed, '+P0,None);ET.PREC='ieee'
        try: o2,_=R('window kernel at ieee',None);o3,_=R('window kernel at ieee, round 0, fp64 on BF16-rounded 4 / 3 bit values',None,rnd='0');o4,_=R('window kernel at ieee, round 0, fp64 on unrounded values',None,rnd='0',ex=unrounded)
        finally: ET.PREC=P0
        _,b=R('TF32 twin of the window kernel, nearest',twin(g1,tf,tf));_,h=R('TF32 twin of the window kernel, cut',twin(g1,lambda x:tf(x,True),lambda x:tf(x,True)));_,c=R('fp32 twin of the window kernel',twin(g1,I,I));e=[max(rel(x[r],y[r]) for x,y in zip(a,z) for r in range(len(S))) for z in(b,h,c)];print(f'[ring] deployed kernel, output against its TF32 twin: nearest {e[0]:.1e}, cut {e[1]:.1e}; against its fp32 twin {e[2]:.1e}')
        T1=dict(tf32_is_the_cause=P0=='tf32' and w(o1,2)>LIM and w(o2,2)<LIM and w(o2,5)<LIM,twin_gives_the_kernel=min(e[:2])<e[2]/10,rows_without_signed_blocks_equal=max(x[3] for x in o1 if 2 not in S[x[1]])<LIM,round0_is_the_bf16_digit=w(o4,2)<LIM)
    else:
        o1,_=R('fp32 twin (cpu163.py)',twin(g1,I,I));R('q in TF32',twin(g1,tf,I));R('weights in TF32',twin(g1,I,tf));o2,_=R('q and weights in TF32 = the card',twin(g1,tf,tf));R('q and weights cut to TF32',twin(g1,lambda x:tf(x,True),lambda x:tf(x,True)))
        R('round 0, fp32 twin, fp64 on BF16-rounded 4 / 3 bit values',twin(g1,I,I),rnd='0');o4,_=R('round 0, fp32 twin, fp64 on unrounded values',twin(g1,I,I),rnd='0',ex=unrounded)
        T1=dict(engine_says_tf32=P0=='tf32',fp32=w(o1,2)<LIM,tf32_moves_it=w(o2,2)>LIM,round0_is_the_bf16_digit=w(o4,2)<LIM)
    print('[why163]',T1);ok=all(T1.values()) and v;print(f'why163 {"PASS" if ok else "FAIL"} {time.time()-t:.0f} s',flush=True);return ok
if __name__=='__main__': sys.exit(not main(sys.argv[1]))
