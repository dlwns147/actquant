"""proj200.py REC.pt OUT [heads] [T] (gs14, one GPU), step 200: the write rule derived for a state whose width changes, against its rivals, closed loop on recorded inputs (q, k, v, gates of one text, 768 heads, matrix + FP8 queue of 8).
S = M + D + E (D = decay + erase, E = new content leaving the queue). Rule 'proj': codes = argmin ||Q - S||^2 subject to <Q - S, B> = 0, B = D, E ('proj3': D, E, M). Lagrangian splits by element: Q = round(S + sum th_j B_j); th solved for THIS write by th <- th - Gram^-1 <Q - S, B> (at most 12 passes, best kept). No table, no clip, no brake.
near  deployed rounding (nearest; quad phase at 2 bit)      tab  today's correction: constants per head and width, clip .5, brake 5 %      balS / balW  the same condition (D, E, M) solved on top of the stochastic / Weyl draw: unbiased by element and balanced (c156; stands for the cube method)      sr  stochastic rounding      weyl  golden-ratio phase dither, not subtracted      near / tab / proj keep the quad phase at 2 bit
schedules: one width all along, and 'drop' = 8 6 4 3 2 in fifths of the text. Out: law a b c by segment (writes >= 16 of a segment), noise ||Q - S||^2 / ||S||^2, read error by the next real query and state error against the exact recurrence, largest norm ratio"""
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
def run(arm,sched):
    O=ini(lambda q,h:q['O0'][h]).to(dev).float();P=torch.stack([deq(R['init'][j]['qp'][:,h],R['init'][j]['qps'][:,h]) for j,h in hs]);Q=torch.stack([deq(R['init'][j]['qv'][:,h],R['init'][j]['qvs'][:,h]) for j,h in hs]);S=O+torch.einsum('nmk,nmv->nkv',P,Q)
    seg=len(sched);L=T_//seg;out=[];g_=torch.Generator(dev).manual_seed(1)
    for si,bw in enumerate(sched):
        bits=torch.full((n,),bw,device=dev);G=torch.zeros(n,4,4,dtype=torch.float64,device=dev);a={k:torch.zeros(n,dtype=torch.float64,device=dev) for k in('noise','read','state','left')};gr=torch.zeros(n,device=dev);c_=0
        for i in range(si*L,(si+1)*L):
            k,v,g,be=(I[z][i] for z in('k','v','a','b'));S,_=RP.gdn(S,k,v,g,be);bk=be[:,None]*k;Rv=RP.fp8_rows(g[:,None,None]*(P-bk[:,None]*(k[:,None]*P).sum(-1,keepdim=True)));A=erase(O,k,g,be);E=Rv[:,0,:,None]*Q[:,0,None];T=A+E;t=torch.full((n,),T0+i,device=dev)
            sg=sg*g if i>si*L or si else g.clone();mt=torch.exp2(torch.log2(sg.double())-torch.floor(torch.log2(sg.double()))).float()[:,None,None] if arm=='ds' else 1.;sg=torch.where(sg<1e-20,sg*2.**60,sg)      # ds: cumulative decay kept outside the codes, its whole powers of two left in the scales
            dec,z0,rf,c=cod.q(T/mt,bits,w,t,psi);dec=dec*mt;rf=rf*mt if arm=='ds' else rf;sp=rf*c;d=RP.quad(t,psi) if bw==2 else 0.;left=None
            if arm=='tab': _,_,dec,_=comp_ref(T,correction(T,O,k,g,be,CO[bw]),z0,rf,c,bits,d if bw==2 else torch.zeros_like(T));dec=dec.float()
            elif arm[:4]=='proj': dec,left=proj(T,[A-O,E]+([O] if arm=='proj3' else []),sp,bw,d,z0,dec)
            elif arm in('sr','weyl','balS','balW'):
                U=torch.rand(T.shape,device=dev,generator=g_) if arm in('sr','balS') else torch.frac(ph0+.6180339887498949*(i%100000));dec=enc(T,sp,bw,0.,U)[1]
                if arm[:3]=='bal': dec,left=proj(T,[A-O,E,O],sp,bw,0.,None,dec,U)
            e=dec-T
            if i-si*L>=16: G+=gram(O,A-O,E,e)
            P=torch.cat([Rv[:,1:],RP.fp8_rows(bk)[:,None]],1);Q=torch.cat([Q[:,1:],RP.fp8_rows(v)[:,None]],1);O=dec;X=O+torch.einsum('nmk,nmv->nkv',P,Q)-S
            q=I['q'][min(i+1,R['T']-1)];r=torch.einsum('nk,nkv->nv',q,X).pow(2).sum(1);r0=torch.einsum('nk,nkv->nv',q,S).pow(2).sum(1)
            a['noise']+=(e.pow(2).sum((1,2))/T.pow(2).sum((1,2)).clamp_min(1e-30));a['read']+=r/r0.clamp_min(1e-12);a['state']+=X.pow(2).sum((1,2))/S.pow(2).sum((1,2)).clamp_min(1e-30);gr=torch.maximum(gr,(X+S).norm(dim=(1,2))/S.norm(dim=(1,2)).clamp_min(1e-15));c_+=1
            if left is not None: a['left']+=left
        out.append(dict(bits=bw,law=fitlaw(G.cpu()).numpy(),gr=gr.cpu().numpy(),**{k:(x/c_).cpu().numpy() for k,x in a.items()}))
    return out
sv={};med=lambda x:float(np.nanmedian(x))
for nm,sc in [('w3',[3]),('w4',[4]),('w2',[2]),('w6',[6]),('drop',[8,6,4,3,2])]:
    for arm in('near','ds'):
        t=time.time();o=run(arm,sc)
        for s in o:
            l=s['law'];p=np.abs(l);print(f"{nm:4s} {arm:5s} {s['bits']}b  law mean a b c {np.round(l.mean(0),4).tolist()} | mean |.| {np.round(p.mean(0),4).tolist()} 90 % {np.round(np.percentile(p,90,0),3).tolist()} | noise med {med(s['noise']):.3e} | read err med {med(s['read']):.4f} mean {np.clip(s['read'],0,10).mean():.4f} | state err med {med(s['state']):.4f} mean {np.clip(s['state'],0,10).mean():.4f} | norm max med {med(s['gr']):.3f} worst {s['gr'].max():.2f} heads > 1.5: {(s['gr']>1.5).sum()} | left {s['left'].mean():.3f} | {time.time()-t:.0f}s",flush=True)
            for k in('law','noise','read','state','gr'): sv[f"{nm}|{arm}|{s['bits']}|{k}"]=s[k]
np.savez(_a[2],heads=np.array(hs),**sv);print('proj200 done',flush=True)
