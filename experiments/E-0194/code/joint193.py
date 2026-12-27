"""joint193.py (step 193): the published edit kappa = 2 of arXiv 2611.40077 for the drivers of arms E (joint193e.py = joint190.py, arm C) and W (joint193w.py = joint187.py, arm Y). Their sections 3, eq. 2 and 4 (read 12-28): a_t = exp(-lam softplus(a + b)), lam = exp(A_log) a head;
A_log <- A_log + ln kappa in every head of every recurrent layer (768 in the 4B), nothing else (write strength, erase, attention as they are), as a checkpoint: prompt and generation. So log a_t is multiplied by kappa, a_t -> a_t^kappa
WHERE  edit() changes the parameter A_log of the 24 GatedDeltaNet modules before the engine is built. The model's forward forms g = -exp(A_log) softplus(a + dt_bias) on ONE line for the prompt and for a decoded token; every consumer gets that g: the prompt's op and its 128-token pieces, the matrix and the queue
       (kernels: X = a (M - b k k^T M) + .., p_j <- a (p_j - b k k^T p_j)), the write correction, every store, the fp32 launch, the fused kernels. Nothing downstream is changed, so no phase, store or kernel can be left out. joint153.py doubled gc at step_ls: decoding only
PRECISION  the checkpoint's A_log is bf16; the sum is kept in fp32 (bf16 would round lam by up to about 1 %), so g = 2 g_original to a few ulp of fp32
SPEC   head 'kappa' (must be there): 2 = the edit; 1 = off: the model and the driver are not touched, arm C / Y bit for bit
CHECK  always: the edited parameters are still in the model at the end. With J115_CHK=1 (the smokes; K193_CHK overrides): g of every prompt piece as the state codec gets it and g of every decoded write as the kernels get it (in the captured graph), against kappa x the g made from the layer's own a and the ORIGINAL A_log. Off by more than 1e-5: the run fails. OUT.k193.npz"""
import math,os
class K2: k=1.;mods=[];A0=[];A1=[];g0={};off={};dec=None;n=None;pre=None;npre=None;sum=None;chk=False;said=False
def layers(model): return [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]
def edit(model,k):
    """A_log + ln k in all heads -> modules, originals"""
    import torch;L=layers(model);assert L and k>0 and not any(hasattr(m,'_k193') for m in L),('no state layer, or edited twice',len(L));o=[]
    for m in L: a=m.A_log.data;assert a.dim()==1 and torch.isfinite(a).all();o.append(a.clone());m.A_log=torch.nn.Parameter((a.double()+math.log(k)).float(),requires_grad=False);m._k193=k
    return L,o
def text(s):
    """joint190 / joint187 text -> with the edit"""
    for a,b in(("BN.install=lambda:(install(rows),xl_install(rows))","BN.install=lambda:(install(rows),xl_install(rows));__import__('joint193').hook(SPEC,BN,J)"),("xl_finish(out)\n","xl_finish(out);__import__('joint193').finish(out,J)\n")):
        assert s.count(a)==1,('joint193: the text has changed',s.count(a),a);s=s.replace(a,b)
    return s
def hook(SPEC,BN,J):
    """around BN.install and the engine's build. kappa 1: nothing"""
    K2.k=float(SPEC['kappa']);assert K2.k in(1.,2.) and all(x['meta'].get('kappa')==SPEC['kappa'] for x in SPEC['rows']),'kappa: 1 or 2, the same in the head and in every row'
    if K2.k==1: print('[j193] kappa 1: decay as in the checkpoint, nothing changed',flush=True);return
    K2.chk=os.environ.get('K193_CHK',os.environ.get('J115_CHK'))=='1';i0,b0=BN.install,BN.EI.build
    def build(model,*a,**k):
        K2.mods,K2.A0=edit(model,K2.k);K2.A1=[m.A_log.data.clone() for m in K2.mods];assert len(K2.mods)==24 and all(a.numel()==32 for a in K2.A0),'24 layers of 32 heads'
        print(f'[j193] kappa {K2.k:g} (2611.40077): A_log + ln {K2.k:g} in {len(K2.mods)} layers x 32 heads, {K2.A0[0].dtype} -> {K2.A1[0].dtype}, before the prompt; lam {min(float(a.float().exp().min()) for a in K2.A0):.4g} .. {max(float(a.float().exp().max()) for a in K2.A0):.4g} -> {min(float(a.exp().min()) for a in K2.A1):.4g} .. {max(float(a.exp().max()) for a in K2.A1):.4g}; checks on g {K2.chk}',flush=True);return b0(model,*a,**k)
    def install(): r=i0();K2.chk and watch(BN);return r
    BN.EI.build,BN.install=build,install      # the drivers' own build wrappers go around this one: the edit comes before anything of the engine
def orig(j,a):
    """log decay of the ORIGINAL checkpoint from the layer's own gate input a [.., H]"""
    import torch;return -K2.A0[j].float().exp()*torch.nn.functional.softplus(a.float()+K2.mods[j].dt_bias)
def dist(g,g0): return ((g.float()-K2.k*g0).abs()/(K2.k*g0).abs().clamp_min(1e-30)).max()
def watch(BN):
    """after the drivers' installs: compare g where it is used"""
    import torch;from statequant.methods_ext.gga import PureWrite;s1,p1,b1=BN.ls126.step_ls,PureWrite.step,BN.EI.build
    def build(model,*a,**k):
        r=b1(model,*a,**k)
        for j,m in enumerate(K2.mods):
            def keep(_m,_i,o,j=j): K2.g0[j]=orig(j,o)
            m.in_proj_a.register_forward_hook(keep)
        d=K2.mods[0].A_log.device;K2.dec=torch.zeros(24,device=d);K2.n=torch.zeros(24,device=d);K2.sum=torch.zeros(24,device=d);K2.pre=torch.zeros(24,device=d);K2.npre=[0]*24;return r
    def step_ls(GS,s,j,qc,kc,vc,gc,*a):
        g0=K2.g0[j].reshape(-1);assert g0.numel()==gc.numel();K2.dec[j].copy_(torch.maximum(K2.dec[j],dist(gc,g0)));K2.n[j].add_(1);K2.sum[j].add_((gc.float().exp()-g0.exp()).view(-1,32).mean(0).sum());return s1(GS,s,j,qc,kc,vc,gc,*a)
    def step(self,ctx):
        g=ctx.pc.inputs()['log_decay']
        if g.shape[1]>1 or ctx.start or ctx.prompt_end:
            j=ctx.layer;o=0 if ctx.start else K2.off[j];n=g.shape[1];g0=K2.g0[j][:,o:o+n];assert g0.shape==g.shape,('pieces of the prompt',j,o,g.shape,K2.g0[j].shape);K2.pre[j]=torch.maximum(K2.pre[j],dist(g,g0));K2.npre[j]+=n;K2.off[j]=o+n
        return p1(self,ctx)
    BN.EI.build,BN.ls126.step_ls,PureWrite.step=build,step_ls,step
def finish(out,J):
    if K2.k==1: return
    import numpy as np,torch;same=all(torch.equal(m.A_log.data,a) and m._k193==K2.k for m,a in zip(K2.mods,K2.A1)) and len(K2.mods)==24;same or J.bad.append('A_log is not the edited one any more');o=dict(kappa=K2.k,A0=torch.stack([a.float() for a in K2.A0]).cpu().numpy(),A1=torch.stack(K2.A1).cpu().numpy());t='not checked in this run'
    if K2.chk:
        p,d,n,s=(x.cpu().numpy() for x in(K2.pre,K2.dec,K2.n,K2.sum));q=np.array(K2.npre);ok=(q>0).all() and (n>0).all() and p.max()<1e-5 and d.max()<1e-5 and (q==q[0]).all() and (n==n[0]).all() and s.sum()<0;ok or J.bad.append(('decay is not kappa x the original',p.max(),d.max(),q.tolist(),n.tolist()));o.update(prompt=p,decode=d,prompt_tokens=q,steps=n,added=s/np.maximum(n,1))
        t=f'g = {K2.k:g} x the original at {q[0]} prompt tokens in the codec\'s pieces (largest relative distance {p.max():.1e}) and in {int(n[0])} steps at the kernels of the state (first step to last, {d.max():.1e}), all 24 layers; a - a0 a write, summed over 768 heads {s.sum()/max(n[0],1):.3f}: '+('PASS' if ok else 'FAIL')
    np.savez(out+'.k193.npz',**o);print(f'[j193] kappa {K2.k:g}: parameters at the end = the edited ones {same}; {t}',flush=True)
