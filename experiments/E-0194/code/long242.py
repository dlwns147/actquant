"""long242.py REC.pt OUT.npz [HEAD-STEP] (container, GPU; step 242, review 1229-0345 D1 + D3): build-up of the state error on REAL consecutive writes (E-0190's long records: 1,536 writes, no repetition), every head x 6 4 3 2 bit x arms
  c deployed (write correction b, c)   z correction off   r correction off, row and column scales taken from the UNROUNDED reference state (2610.15139's tie: is the build-up scale feedback?)
  m correction off, rounded at every 8th write only (diagnosis; PACE 2610.29545 and our Q9 have it)   p = c with the first 256 inputs repeated (what steps 239, 241 did)
Repairs step 239's and 241's 2-bit rows: comp_ref and the flips now get the dither phase (they got 0, so 2-bit codes made with the phase were decoded without it; 6 4 3 bit and all GPU numbers are not touched).
Saves per head, width, arm, window: read error energy, read energy, their product, state error over state energy, and the terms of |E'|^2 = |AE|^2 + |r|^2 + 2<AE,r> over |S|^2: carried, noise, cross; mean |scale|"""
import os,sys,time,types,numpy as np,torch
rec,out=sys.argv[1:3];ST=int(sys.argv[3]) if len(sys.argv)>3 else 1;sys.argv=['cmp191.py','replay'];HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[os.path.join(HERE,'..','..','E-0191','code')];f=os.path.join(HERE,'..','..','E-0191','code','cmp191.py');s=open(f).read();s=s[:s.index("if __name__ == '__main__' and len(sys.argv)")];C=types.ModuleType('cmp191_ref');C.__file__=f;exec(compile(s,f,'exec'),C.__dict__)
import replay190 as R9,replay187 as RP,replay187d as RD;torch.set_grad_enabled(False);B='/SSD/actquant_rloop/';dv=torch.device('cuda');torch.backends.cuda.matmul.allow_tf32=False
R=torch.load(rec,map_location='cpu',weights_only=False,mmap=True);Hk,H=R['Hk'],R['H'];U0=torch.tensor(np.load(B+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]);W=(6,4,3,2);AR='czrmp';co_={w:np.load(B+f'E-0191/out/coef/U{w}z_cmp.npz') for w in W};pl={w:torch.load(B+f'E-0194/V178w{w}.pt',map_location='cpu',weights_only=False)['plan'] for w in W}
WN=[(0,16),(16,64),(64,128),(128,256),(256,512),(512,1024),(1024,1536)];N=min(int(os.environ.get('N','1536')),R['T']-1);WN=[(p,min(r,N)) for p,r in WN if p<N];al=[x for x in range(768) if x%ST==0 or (ST>1 and x in(6,16,17,75,9,19))];res=np.full((768,4,len(AR),len(WN),8),np.nan,np.float32);cod=RD.CodecD(dv);t0=time.time();deq=lambda c,s:c.view(torch.float8_e4m3fn).float()*s[...,None];CH=int(os.environ.get('CH','48'))
print('writes',N,'of',R['T'],'heads',len(al),'text',R['rid'],flush=True);sq=lambda x:(x*x).sum((1,2))
for a0 in range(0,len(al),CH):
    uh=[divmod(x,32) for x in al[a0:a0+CH]];jobs=[(x,w,a) for x in range(len(uh)) for w in W for a in AR];n=len(jobs);ix=torch.tensor([x for x,*_ in jobs],device=dv);bits=torch.tensor([w for _,w,_ in jobs],device=dv);arm=np.array([a for *_,a in jobs]);is_=lambda c:torch.tensor(arm==c,device=dv)[:,None,None]
    J=lambda x:uh[x][0];Hh=lambda x:uh[x][1];wt=torch.stack([torch.as_tensor(np.asarray(pl[w][sorted(pl[w])[J(x)]][1])).float()[Hh(x)] for x,w,_ in jobs]).to(dv);co=torch.tensor(np.array([[co_[w][y][J(x),Hh(x)] if a in'cp' else 0. for y in('ah','bh','ch')] for x,w,a in jobs]),dtype=torch.float32,device=dv);kap=torch.full((n,1,1),float(co_[4]['kap']),device=dv)
    U=torch.stack([U0[j,h,:,:8] for j,h in uh]).to(dv)[ix];I=RP.prep(R['inputs'],uh,Hk,H,dv,R['layers'][0]['l2']);psi=cod.psi(uh,dv)[ix];two=bits==2;i2=two.nonzero()[:,0];ir=is_('r')[:,0,0].nonzero()[:,0];im=is_('m');ip=is_('p')[:,0,0]
    S=torch.stack([R['init'][j]['O0'][h] for j,h in uh]).float().to(dv)[ix];P=torch.stack([deq(R['init'][j]['qp'][:,h],R['init'][j]['qps'][:,h]) for j,h in uh]).to(dv)[ix];Q=torch.stack([deq(R['init'][j]['qv'][:,h],R['init'][j]['qvs'][:,h]) for j,h in uh]).to(dv)[ix];T0=R['init'][0]['TT0']
    O=cod.q(S,bits,wt,torch.full((n,),T0-1,device=dv),psi)[0].float();A=torch.zeros(len(WN),n,8,device=dv,dtype=torch.float64);lam=torch.full((n,),32.,device=dv);ph=torch.zeros_like(S)
    for i in range(N):
        g_=lambda z,d=0:torch.where(ip.view(-1,*[1]*(I[z].dim()-2)),I[z][(i+d)%256][ix],I[z][i+d][ix]);k,v,g,be=(g_(z) for z in('k','v','a','b'));bk=be[:,None]*k;Rv=RP.fp8_rows(g[:,None,None]*(P-bk[:,None]*(k[:,None]*P).sum(-1,keepdim=True)));E=Rv[:,0,:,None]*Q[:,0,None];S=C.erase(S,k,g,be)+E;T=C.erase(O,k,g,be)+E;t=torch.full((n,),T0+i,device=dv)
        ph[i2]=RP.quad(t[i2],psi[i2]);dec,z0,rf,c=cod.q(T,bits,wt,t,psi)
        _,_,r2,c2=cod.q(S[ir],bits[ir],wt[ir],t[ir],psi[ir]);rf[ir]=r2;c[ir]=c2;sp=rf*c;qm,u=RD.levels(bits);X=T[ir];zr=torch.where(two[ir][:,None,None],cod.D.z_sub(X,sp[ir],ph[ir]),torch.round(X/r2/c2).nan_to_num().maximum(-qm[ir]).minimum(qm[ir]));z0[ir]=zr
        X,z,dec,_=C.comp_ref(T,C.correction(T,O,k,g,be,co),z0,rf,c,bits,ph,kap,.05);X,dec=X.float(),dec.float()
        e0=dec-X;za=z+u*torch.where((e0<0)==(sp>0),1.,-1.);alt=torch.where(two[:,None,None],cod.D.dec_mode(1,sp,za,ph),sp*za);ok=(za.abs()<=qm)&(sp!=0)&(e0!=0);fl=R9.rsr(e0,alt-X,ok,U,lam);On=torch.where(fl,alt,dec)
        if i%8!=7: On=torch.where(im,T,On)
        P=torch.cat([Rv[:,1:],RP.fp8_rows(bk)[:,None]],1);Q=torch.cat([Q[:,1:],RP.fp8_rows(v)[:,None]],1);AE=T-S;rr=On-T;O=On;q=g_('q',1) if i+1<R['T'] else k;a=torch.einsum('nk,nkv->nv',q,S);b=torch.einsum('nk,nkv->nv',q,O)-a;m=next(m for m,(p,r) in enumerate(WN) if i<r);e=sq(S).clamp_min(1e-30)
        A[m]+=torch.stack([(b*b).sum(-1),(a*a).sum(-1),(a*b).sum(-1),sq(O-S)/e,sq(AE)/e,sq(rr)/e,2*(AE*rr).sum((1,2))/e,sp.abs().mean((1,2))],1)
        if a0==0 and i in(9,99): print(i,round(time.time()-t0,1),'s, GB',round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
    A=(A/torch.tensor([r-p for p,r in WN],device=dv)[:,None,None]).permute(1,0,2).cpu().numpy()
    for y,(x,w,a) in enumerate(jobs): res[al[a0+x],W.index(w),AR.index(a)]=A[y]
    print('heads to',al[min(a0+CH,len(al))-1],round(time.time()-t0),'s',flush=True)
    np.savez(out+'.tmp.npz',res=res,W=W,WN=WN,AR=AR,rid=R['rid'])
os.replace(out+'.tmp.npz',out)
for x in(16,17,6,75,9,19):
    if x in al:
        for y,a in enumerate(AR): print(f'L{x//32}h{x%32} {a} read error / true read, last window 6 4 3 2:',(res[x,:,y,-1,0]/res[x,:,y,-1,1]).round(3),'state',res[x,:,y,-1,3].round(2),'scale / r arm',(res[x,:,y,-1,7]/res[x,:,2,-1,7]).round(2))
for y,a in enumerate(AR): l=res[al][:,:,y,-1];q=l[...,0];print(a,'heads',len(al),'read error: 4 > 3 in',int((q[:,1]>q[:,2]).sum()),'4 > 2 in',int((q[:,1]>q[:,3]).sum()),'3 > 2 in',int((q[:,2]>q[:,3]).sum()),'| median state error',np.median(l[...,3],0).round(3))
print('LONG242 done')
