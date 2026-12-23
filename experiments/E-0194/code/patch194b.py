"""patch194b.py (step 12 redone, partner p6): = patch194.py with the text's own close INCLUDED and the sampler's own p(close) saved (pf). Was: step 10. Does the OLD part of a head's readout act by what it says or only by being there? Forced texts, exact fp32 states, forward only, readout of chosen heads replaced BEFORE the per-head RMSNorm.
r_X = readout of the exact state, r_Y = readout of the state that loses old content (law a of L22), O = r_X - r_Y. Arms per text: none r_X | full r_Y | rot0, rot1: r_Y + R O, R a fixed random rotation of the value space (same size, no meaning) | other: r_Y + the O of another text at the same place, scaled to |O|.
env SRC=1 (step 11b): only the lost part that came from one source is removed: open = the last 4 prompt tokens and the first 28 of the thinking | early = the next up to 1,024 | late = the rest | allbut = everything but open. env SRC=2 (step 12): only none and full.
usage: patch194.py OUT.npz SPEC[,SPEC] SET HEADS LO HI [B]; HEADS = 17.28+18.18 or all22. Saves log p(</think>) and log p(own token) per arm, text, token."""
import sys,os,time,json,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import grad194 as G
SRC=os.environ.get('SRC')=='1';TWO=os.environ.get('SRC')=='2';ARM=['none','full'] if TWO else ['none','full','open','early','late','allbut'] if SRC else ['none','full','rot0','rot1','other'];NA=len(ARM);dev='cuda';CF=np.load(G.D+f"E-0191/out/coef/{os.environ.get('CFN','L22')}_lin.npz")['a'];HS={};BL=[None,None];ROT={}
@torch.no_grad()
def scan(q,k,v,g,be,a=None):
    T,n,K=q.shape;S=torch.zeros(n,K,v.shape[-1],device=dev);o=torch.empty_like(v)
    if a is None:
        gb=g[...,None]
        for t in range(T):
            kS=(k[t][:,None]@S)[:,0];w=be[t][:,None]*(v[t]-gb[t]*kS);S=torch.baddbmm(gb[t][...,None]*S,k[t][...,None],w[:,None]);o[t]=(q[t][:,None]@S)[:,0]
        return o
    P=torch.zeros(n,8,K,device=dev);V=torch.zeros(n,8,v.shape[-1],device=dev);z=torch.zeros_like(a)
    for t in range(T): S,P,V,o[t]=G.step(S,P,V,q[t],k[t],v[t],g[t],be[t],a,z,z)
    return o
class Sc:
    @staticmethod
    def apply(q,k,v,g,be,co):
        j=int(co[0,0]);o=scan(q,k,v,g,be);H=HS.get(j)
        if H is None: return o
        T,n,_=q.shape;R=n//32;h=torch.tensor(H,device=dev);ix=(torch.arange(R,device=dev)[:,None]*32+h).reshape(-1);a=torch.tensor(CF[j,H],device=dev,dtype=torch.float32).repeat(R);y=scan(q[:,ix],k[:,ix],v[:,ix],g[:,ix],be[:,ix],a)
        x=o[:,ix];D=x-y;m=len(H);f=lambda z:z.reshape(T,NA,R//NA,m,-1);x,y,D=f(x),f(y),f(D);r=x.clone();r[:,1]=y[:,1]
        if TWO: o[:,ix]=r.reshape(T,-1,r.shape[-1]);return o
        if SRC:
            B=R//NA;sel=lambda z:z[:,ix].reshape(T,NA,B*m,*z.shape[2:]);Q=[sel(z) for z in(q,k,v,g,be)];pos=torch.arange(T,device=dev)[:,None]-torch.tensor(BL[1],device=dev).repeat_interleave(m);op=(pos>=-4)&(pos<28);W=[op,(pos>=28)&(pos<1024),pos>=1024,~op];ar=torch.tensor(CF[j,H],device=dev,dtype=torch.float32).repeat(B)
            for s_,w_ in enumerate(W): z=[Q[0][:,2+s_],Q[1][:,2+s_],Q[2][:,2+s_]*w_[...,None],Q[3][:,2+s_],Q[4][:,2+s_]];r[:,2+s_]=x[:,2+s_]-(scan(*z)-scan(*z,ar)).reshape(T,B,m,-1)
            o[:,ix]=r.reshape(T,-1,r.shape[-1]);return o
        for s in(0,1): r[:,2+s]=y[:,2+s]+torch.einsum('tbhv,hvw->tbhw',D[:,2+s],torch.stack([ROT.setdefault((j,z,s),torch.linalg.qr(torch.randn(128,128,generator=torch.Generator().manual_seed(1000*j+10*z+s)))[0].to(dev)) for z in H]))
        d=D[:,4];B=R//NA;s=[b+1 if b+1<B else max(b-1,0) for b in range(B)];tt=torch.arange(T,device=dev)[:,None].expand(T,B).clone()
        for b in range(B): tt[:,b].clamp_(max=BL[0][s[b]]-1)
        d2=torch.stack([d[tt[:,b],s[b]] for b in range(B)],1);r[:,4]=y[:,4]+d2*(d.norm(dim=-1,keepdim=True)/d2.norm(dim=-1,keepdim=True).clamp(min=1e-12));o[:,ix]=r.reshape(T,-1,r.shape[-1]);return o
def tail(m,h,y):
    """log p(close), log p(own token), and the SAMPLER's p(close): top-20, then top-p 0.95 as engine98i.Sampler"""
    z=m.lm_head(h).float();l=torch.log_softmax(z,-1);tv,ti=torch.topk(z,20,-1);cum=torch.softmax(tv,-1).flip(-1).cumsum(-1);rem=cum<=.05;rem[...,-1]=False;pr=torch.softmax(tv.masked_fill(rem.flip(-1),float('-inf')),-1);return l[...,G.CL].clone(),l.gather(-1,y[...,None])[...,0],(pr*(ti==G.CL)).sum(-1)
if __name__=='__main__':
    out,sp,st,hs,lo,hi=sys.argv[1:7];B=int(sys.argv[7]) if len(sys.argv)>7 else 8;m=G.load();G.Scan=Sc
    for l,h in ([(int(a),int(b)) for a,b in zip(*np.where(CF<-.01))] if hs=='all22' else [tuple(map(int,x.split('.'))) for x in hs.split('+')]): HS.setdefault(l,[]).append(h);assert CF[l,h]!=0
    for j in range(24): G.CO[j]=None
    X=G.rows(sp,st)[int(lo):int(hi)];TM=int(os.environ.get('TMAX',0)) or 10**9;PC,OW,ID,PF=[],[],[],[]
    for i in range(0,len(X),B):
        t0=time.time();x=X[i:i+B];b=len(x);q=[(y['prompt_ids'],y['hist'][:min(y['meta']['think'] or len(y['hist']),TM)+1]) for y in x];BL[0]=[len(u)+len(w)-1 for u,w in q];BL[1]=[len(u) for u,w in q];T=max(BL[0])+1;assert TWO;I=torch.zeros(b,T,dtype=torch.long)
        for r,(u,w) in enumerate(q): I[r,:len(u)+len(w)]=torch.tensor(u+w)
        I=I.repeat(NA,1).to(dev)
        for j in range(24): G.CO[j]=torch.full((3,NA*b,32),float(j),device=dev)
        with torch.no_grad():
            h=m.model(inputs_embeds=m.model.embed_tokens(I[:,:-1]),use_cache=False).last_hidden_state;w=max(16,1024//len(I));r=[tail(m,h[:,c:c+w],I[:,1+c:1+c+w]) for c in range(0,T-1,w)];pc,ow,pf=(torch.cat([z[u] for z in r],1).float().cpu().numpy() for u in(0,1,2))
        for r,(u,w) in enumerate(q): s=slice(len(u)-1,len(u)+len(w)-1);PC.append(pc[r::b,s]);OW.append(ow[r::b,s]);PF.append(pf[r::b,s]);ID.append(x[r]['rid'])
        e=[np.exp(PC[-1-r]).sum(1) for r in range(b)];print(hs,i,len(X),'tokens',T,f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB log ratio to none',{a:round(float(np.log(sum(z[n] for z in e)/sum(z[0] for z in e))),3) for n,a in enumerate(ARM)},flush=True)
    np.savez(out,arms=ARM,rid=ID,n=[x.shape[1] for x in PC],pc=np.concatenate(PC,1).astype(np.float32),ow=np.concatenate(OW,1).astype(np.float32),pf=np.concatenate(PF,1).astype(np.float32));print('ok')
