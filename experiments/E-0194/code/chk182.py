"""chk182.py (step 182): the check 'matrix read against 1 + x' of joint149.py, stated for scales kept in FP16. Put into the driver's text by refill182.py; no file is edited. Acts only with J115_CHK=1.
Why: the loss multiplies the 128 column scales of a head (FP16) by 1 + x and rounds each once. Below 6.1e-5 FP16 has a fixed step of 6.0e-8, so a head whose matrix is nearly zero has scales of a few steps and s (1 + x) can round back to s: the slope is then 1, not 1 + x (r2866: miss .021190027 = |x| of layer 23 head 31 at 6 bit). A fixed limit on the slope tests the size of the state there, not the read.
What is asked instead, for EVERY head of every sample (last layer, as before):
  exact    matrix the kernel read = the stored codes with the scales half(s (1 + x)), every value bit for bit (xl_both(.., on), the driver's own reference for the first read after a conversion)
  slope    |<y, M0> / <M0, M0> - (1 + x)| <= sum_j E_j (step(s_j) / 2) / s_j / sum_j E_j + 2e-6: the most that one rounding of each scale can do (E_j = energy of column j; 2e-6 = FP32 products). For normal scales this is at most 4.9e-4, tighter than the old 2e-3. x here is the table's (XL.X, S158.X.xl), not the graph's
Heads over the old limit are printed: head, store, energy, its share of the head's median energy, slope, scales in steps, scales left unchanged. OUT.chk182.npz: smp [row, tokens emitted], store, energy, slope, want, bound, top (largest scale) [sample, head], diff [sample]"""
import torch
SM=[]
def scales(XL,S158,V2,S,r,z):
    """column scales of every head of row r in the store it is in [H, 128], before the loss"""
    at=S158.X.at[z][r];o=None
    for k,(L,d) in enumerate(((XL.lay[z],S[z]),(V2.W.L[z],V2.W.d[z]),*((w.L[z],w.d[z]) for w in S158.X.M))):
        i=torch.tensor([list(range(h[2]+h[4]-128,h[2]+h[4])) for h in L.heads],device=d['aux'].device);a=d['aux'][r][i];assert a.dtype==torch.float16;o=a if o is None else torch.where((at==k)[:,None],a,o)
    return o
def step(s):
    """distance of neighbouring FP16 numbers at s"""
    e=torch.frexp(s.abs().float())[1];return torch.ldexp(torch.ones_like(s,dtype=torch.float32),(e-11).clamp_min(-24)).double()
def judge(y,M0,M1,s,w,meta,store):
    """y read, M0 stored, M1 expected [H, K, V]; s scales before; w = 1 + x [H]"""
    diff=int((y.float()!=M1.float()).sum());y,M0=y.double(),M0.double();E=M0.square().sum(1);e=E.sum(1);sd=s.double().abs();c=(y*M0).sum((1,2))/e.clamp_min(1e-300)
    b=(E*torch.where(sd>0,step(s)/2/sd.clamp_min(1e-30),0.)).sum(1)/e.clamp_min(1e-300)+2e-6;same=(s.float()*w[:,None].float()).to(s.dtype)==s
    SM.append((meta,store,*(v.cpu().numpy() for v in(e,c,w,b,sd.amax(1),same.sum(1),(sd/step(s)).amax(1))),diff))
def finish(J,out):
    if not SM: return
    import numpy as np;m,k,e,c,w,b,t,u,n=(np.stack([x[i] for x in SM]) for i in range(9));d=np.array([x[9] for x in SM]);p=e>0;miss=np.where(p,abs(c-w),0.);med=np.array([[np.median(e[m[:,0]==r][:,h]) for h in range(e.shape[1])] for r in range(int(m[:,0].max())+1)])
    np.savez_compressed(out+'.chk182.npz',smp=m,store=k,energy=e,slope=c,want=w,bound=b,top=t,diff=d);over=p&(miss>2e-3);slip=p&(miss>b)
    print(f'[chk182] {len(m)} samples x {e.shape[1]} heads: values read != codes x half(s (1 + x)): {int(d.sum())} of {len(m)*e.shape[1]*16384}; heads outside the rounding bound {int(slip.sum())}; largest miss / bound {(miss/b)[p].max():.3f}; over the old limit 2e-3: {int(over.sum())}, largest miss elsewhere {np.where(over,0,miss).max():.1e}',flush=True)
    for i,h in list(zip(*np.nonzero(over)))[:40]: r=int(m[i,0]);print(f'[chk182] row {r} tokens {int(m[i,1])} head {h} store {k[i,h]}: energy {e[i,h]:.2e} = {e[i,h]/max(med[r,h],1e-300):.1e} of its median; slope {c[i,h]:.6f} want {w[i,h]:.6f} bound {b[i,h]:.1e}; largest scale {t[i,h]:.2e} = {n[i,h]:.0f} FP16 steps, {u[i,h]} of 128 scales unchanged',flush=True)
    if d.any(): J.bad.append(('matrix read != codes x half(scale (1 + x)), values',int(d.sum())))
    if slip.any(): J.bad.append(('slope outside what rounding the scales can do, heads',int(slip.sum())))
def adapt(t):
    for a,b in(("low[z],xl_both(S,r,z)))","low[z],(xl_both(S,r,z),xl_both(S,r,z,float(XL.on[r])),CH182.scales(XL,S158,V2,S,r,z))))"),
        ("for r,n,k,M0 in q:\n        y=C.BUF['Y'][r].double();","for r,n,k,(M0,M1,s0) in q:\n        y=C.BUF['Y'][r];k0=k.copy();"),
        ("w=1+mx*bool(XL.on[r]);","w=1+mx*bool(XL.on[r]);CH182.judge(y,M0,M1,s0,w,(r,n),k0);y=y.double();"),
        ("if len(s) and not(s[:,4].max()<2e-3 and (s[~on,5]==1).all())","CH182.finish(J,out)\n    if len(s) and not (s[~on,5]==1).all()")): assert t.count(a)==1,(t.count(a),a);t=t.replace(a,b)
    return t.replace("class XL:","import chk182 as CH182\nclass XL:",1)
def test():
    """the statement itself, without the driver: normal and nearly empty heads pass, wrong reads are refused"""
    import numpy as np;torch.manual_seed(0);H=32;q=torch.randint(-31,32,(H,128,128)).float();R=torch.rand(H,128)+.5;x=-torch.rand(H)*.06-.005;x[31]=-.021190027
    top=torch.full((H,),1e-3);top[31]=1.3e-6;top[30]=6e-6;top[29]=2e-5;s=(top[:,None]*(.2+.8*torch.rand(H,128))).half();f=lambda s,q=q:R[:,:,None]*s.float()[:,None]*q;w=(1+x).double();r=lambda s,x:(s.float()*(1+x[:,None])).half();M0,M1=f(s),f(r(s,x));no=x.clone();no[3]=0;no31=x.clone();no31[31]=-.5;q2=q.clone();q2[5]=q2[6]
    for n,y,want in(('right read',M1,(0,0)),('head 3 not scaled',f(r(s,no)),(1,1)),('nearly empty head scaled by .5',f(r(s,no31)),(1,1)),('codes of another head',f(r(s,x),q2),(1,1)),('one value off',M1+0,(1,0))):
        if n=='one value off': y[7,3,3]*=1+1e-6
        SM.clear();judge(y,M0,M1,s,w,(0,0),np.zeros(H,int));a=SM[0];slip=int((abs(a[3]-a[4])>a[5]).sum());got=(int(a[9]>0),int(slip>0));print(f'[chk182 test] {n}: values off {a[9]}, heads outside the bound {slip}; miss of heads 29, 30, 31: {np.abs(a[3]-a[4])[29:].round(6)}, the rest {np.abs(a[3]-a[4])[:29].max():.1e}:','PASS' if got==want else 'FAIL')
if __name__=='__main__': test()
