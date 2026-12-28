"""dith208.py (step 208): queue204.py with K = 8 and two roundings at every width: near = nearest, sub = subtractive quad dither (the phase used today at 2 bit only; decode subtracts it, so one write has the same noise variance as nearest and no bias inside the range). User 12-28: why is the dither at 2 bit only?"""
import sys,os,json,time,numpy as np,torch
R0='/SSD/actquant_rloop/work/rloop/experiments/';sys.path[:0]=[R0+x for x in('E-0187/code','E-0190/code','E-0190/codeq','E-0191/code')];torch.set_grad_enabled(False)
_a=sys.argv;sys.argv=[_a[0]];import importlib.util as IU
import replay187 as RP,replay187d as RD,dithlib170 as DL
src=open(R0+'E-0191/code/cmp191.py').read();i=src.index('# ---------------------------------------------------------------- torch reference');j=src.index('# ---------------------------------------------------------------- tests');C={'np':np,'torch':torch,'KAP':.5,'TAU':.05};exec(src[i:j],C)
erase,correction,comp_ref,fitlaw,gram=(C[k] for k in('erase','correction','comp_ref','fitlaw','gram'));dev=torch.device('cuda')
R=torch.load(_a[1],map_location='cpu',weights_only=False,mmap=True);Hk,H=R['Hk'],R['H'];hs=[(j,h) for j in range(R['NL']) for h in range(H)]
if len(_a)>3: hs=hs[::max(1,len(hs)//int(_a[3]))]
n=len(hs);T_=min(R['T'],int(_a[4])) if len(_a)>4 else R['T'];I=RP.prep(R['inputs'],hs,Hk,H,dev,R['layers'][0]['l2']);w=torch.stack([R['layers'][j]['w'][h] for j,h in hs]).to(dev);cod=RD.CodecD(dev);psi=cod.psi(hs,dev);T0=R['init'][0]['TT0']
deq=lambda c,s:(c.view(torch.float8_e4m3fn).float()*s[...,None]).to(dev);ini=lambda f:torch.stack([f(R['init'][j],h) for j,h in hs])
CO={b:torch.tensor(np.stack([np.load(f'/SSD/actquant_rloop/E-0191/out/coef/U{b}z_cmp.npz')[k] for k in('ah','bh','ch')],-1)[[j for j,_ in hs],[h for _,h in hs]],dtype=torch.float32,device=dev) for b in(8,6,4,3,2)}
ph0=torch.rand(n,128,128,device=dev,generator=torch.Generator(dev).manual_seed(0))
def enc(X,sp,bits,d,U=None):
    if U is not None:
        qm=3. if bits==2 else 2.**(bits-1)-1;u=2. if bits==2 else 1.;y=torch.where(sp!=0,X/sp,0*X);k=(y+qm)/u;f=torch.floor(k);return None,sp*((f+(U<k-f))*u-qm).clamp(-qm,qm)
    if bits==2: z=DL.z_sub(X,sp,d);return z,DL.dec_mode(1,sp,z,d)
    q=2.**(bits-1)-1;z=torch.where(sp!=0,torch.round(X/sp),0*X).clamp(-q,q);return z,sp*z
def proj(S,B,sp,bits,d,z0,dec0,U=None):
    F=torch.stack([b.flatten(1) for b in B],1).double();G=F@F.transpose(1,2);s=G.diagonal(dim1=1,dim2=2).clamp_min(1e-300).sqrt();Gi=torch.linalg.pinv(G/s[:,:,None]/s[:,None],hermitian=True,rtol=1e-6)
    th=torch.zeros(n,len(B),dtype=torch.float64,device=dev);best=dec0;m=None;f0=None
    for it in range(13):
        dec=dec0 if it==0 else enc(S+sum(th[:,j,None,None].float()*b for j,b in enumerate(B)),sp,bits,d,U)[1]
        f=(F@(dec-S).flatten(1).double()[...,None])[...,0]/s;u=(Gi@f[...,None])[...,0];v=(u*f).sum(1)
        if m is None: m=v.clone();f0=v.clone()
        else: ok=v<m;m=torch.where(ok,v,m);best=torch.where(ok[:,None,None],dec,best)
        th=th-u/s
    return best,(m/f0.clamp_min(1e-300)).clamp(max=1)
def run(K,sched,arm='near'):
    O=ini(lambda q,h:q['O0'][h]).to(dev).float();P=torch.stack([deq(R['init'][j]['qp'][:,h],R['init'][j]['qps'][:,h]) for j,h in hs]);Q=torch.stack([deq(R['init'][j]['qv'][:,h],R['init'][j]['qvs'][:,h]) for j,h in hs]);S=O+torch.einsum('nmk,nmv->nkv',P,Q)
    if K<8: O=O+torch.einsum('nmk,nmv->nkv',P[:,:8-K],Q[:,:8-K]);P=P[:,8-K:];Q=Q[:,8-K:]
    if K>8: z=torch.zeros(n,K-8,128,device=dev);P=torch.cat([z,P],1);Q=torch.cat([z,Q],1)
    seg=len(sched);L=T_//seg;out=[];g_=torch.Generator(dev).manual_seed(1)
    for si,bw in enumerate(sched):
        bits=torch.full((n,),bw,device=dev);G=torch.zeros(n,4,4,dtype=torch.float64,device=dev);a={k:torch.zeros(n,dtype=torch.float64,device=dev) for k in('noise','read','state','left','rabs','sabs','gam','lna','grow')};gr=torch.zeros(n,device=dev);c_=0
        for i in range(si*L,(si+1)*L):
            k,v,g,be=(I[z][i] for z in('k','v','a','b'));S,_=RP.gdn(S,k,v,g,be);bk=be[:,None]*k;Rv=RP.fp8_rows(g[:,None,None]*(P-bk[:,None]*(k[:,None]*P).sum(-1,keepdim=True))) if K else None;A=erase(O,k,g,be);E=Rv[:,0,:,None]*Q[:,0,None] if K else RP.fp8_rows(bk)[:,:,None]*RP.fp8_rows(v)[:,None];T=A+E;t=torch.full((n,),T0+i,device=dev)
            dec,z0,rf,c=cod.q(T,bits,w,t,psi);sp=rf*c;d=RP.quad(t,psi) if bw==2 else 0.;left=None
            if arm=='tab': _,_,dec,_=comp_ref(T,correction(T,O,k,g,be,CO[bw]),z0,rf,c,bits,d if bw==2 else torch.zeros_like(T));dec=dec.float()
            elif arm[:4]=='proj': dec,left=proj(T,[A-O,E]+([O] if arm=='proj3' else []),sp,bw,d,z0,dec)
            elif arm in('sr','weyl','balS','balW'):
                U=torch.rand(T.shape,device=dev,generator=g_) if arm in('sr','balS') else torch.frac(ph0+.6180339887498949*(i%100000));dec=enc(T,sp,bw,0.,U)[1]
                if arm[:3]=='bal': dec,left=proj(T,[A-O,E,O],sp,bw,0.,None,dec,U)
            if arm=='sub' and bw>2: qm=2.**(bw-1)-1;d_=RP.quad(t,psi);dec=torch.where(sp!=0,sp*((torch.round(T/sp+d_).clamp(-qm,qm)-d_).clamp(-qm,qm)),0*T)
            if arm=='near' and bw==2: dec=enc(T,sp,2,torch.zeros_like(T))[1]
            e=dec-T
            if i-si*L>=16: G+=gram(O,A-O,E,e)
            nl=lambda x:x.double().pow(2).sum((1,2)).clamp_min(1e-300).log()/2
            a['gam']+=nl(dec)-nl(T);a['lna']+=nl(A)-nl(O);a['grow']+=nl(dec)-nl(O)
            O=dec
            if K: P=torch.cat([Rv[:,1:],RP.fp8_rows(bk)[:,None]],1);Q=torch.cat([Q[:,1:],RP.fp8_rows(v)[:,None]],1)
            X=(O+torch.einsum('nmk,nmv->nkv',P,Q) if K else O)-S
            q=I['q'][min(i+1,R['T']-1)];r=torch.einsum('nk,nkv->nv',q,X).pow(2).sum(1);r0=torch.einsum('nk,nkv->nv',q,S).pow(2).sum(1)
            a['rabs']+=r;a['sabs']+=r0;a['noise']+=(e.pow(2).sum((1,2))/T.pow(2).sum((1,2)).clamp_min(1e-30));a['read']+=r/r0.clamp_min(1e-12);a['state']+=X.pow(2).sum((1,2))/S.pow(2).sum((1,2)).clamp_min(1e-30);gr=torch.maximum(gr,(X+S).norm(dim=(1,2))/S.norm(dim=(1,2)).clamp_min(1e-15));c_+=1
            if left is not None: a['left']+=left
        out.append(dict(bits=bw,law=fitlaw(G.cpu()).numpy(),gr=gr.cpu().numpy(),**{k:(x/c_).cpu().numpy() for k,x in a.items()}))
    return out
sv={};med=lambda x:float(np.nanmedian(x))
for bw in(8,6,4,3,2):
    for arm in('near','sub'):
        o=run(8,[bw],arm)[0];L=o['law']
        print(f"{bw} bit {arm:4s} | read err med {med(o['read']):.5f} mean {np.clip(o['read'],0,10).mean():.5f} | pooled {np.nansum(o['rabs'])/np.nansum(o['sabs']):.5f} | write noise {med(o['noise']):.3e} | mean |a b c| {np.abs(L).mean(0).round(4).tolist()} | norm > 1.5: {(o['gr']>1.5).sum()}",flush=True)
        g,l=o['gam'],o['lna'];b=g+l>0
        print(f"     gamma = mean ln |Q(X)| / |X| a write: median {med(g):+.5f} 5 % {np.nanpercentile(g,5):+.5f} 95 % {np.nanpercentile(g,95):+.5f} | > 0 in {(g>0).sum()} | gamma + ln a > 0 in {b.sum()} heads {[hs[i]+(round(float(g[i]),5),round(float(l[i]),5),round(float(o['gr'][i]),2)) for i in np.argsort(-(g+l))[:8]]}",flush=True)
        for k in('gam','lna','grow','law','noise','read','state','gr','rabs','sabs'): sv[f'{bw}|{arm}|{k}']=o[k]
np.savez(_a[2],heads=np.array(hs),**sv);print('dith208 done',flush=True)
