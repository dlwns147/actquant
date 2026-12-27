"""rep159b.py (container, CPU; step 159 B): does a constant ah reach the law of the last plan at 6 and 4 bit? Closed loop on recorded inputs of one history: codec, RSR and constants are the reference code of cmp191.replay (copied loop; the width of a head is given, one history = one law fit).
  rep159b.py REC.pt OUT.npz STEP PART OF      every STEP-th head of 768, share PART of OF.   Arms, each at 6 and 4 bit, kap 127, b and c constants = U{w}u's:
     u     as measured on the GPU (ah = 0, kap .5): the replay against the GPU law
     f     ah of the formula of U8h: (a* - a) / (1 + b)
     s     the loss by the scales: stored matrix times 1 + x before the write (rcmp78 / joint149), x = (1 + a*) / (1 + a) - 1, ah = 0"""
import os,sys,json,numpy as np,torch
rec,out,ST,PT,OF=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]);sys.argv=['cmp191.py','replay'];HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[os.path.join(HERE,'..','..','E-0191','code')]
import types
def law_inputs(): z=np.load('/SSD/actquant_rloop/E-0194/'+os.environ.get('IN','rep159b_in.npz'));return {(w,a):z[f'{a}{w}'] for w in(6,4) for a in ARMS},z['W']
ARMS=os.environ.get('ARMS','ufs')
if __name__=='__main__':
    # cmp191.py's definitions only: its command part needs a full argument list
    f=os.path.join(HERE,'..','..','E-0191','code','cmp191.py');s=open(f).read();s=s[:s.index("if __name__ == '__main__' and len(sys.argv)")];C=types.ModuleType('cmp191_ref');C.__file__=f;exec(compile(s,f,'exec'),C.__dict__)
    import replay190 as R9,replay187 as RP,replay187d as RD;torch.set_grad_enabled(False);torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    R=torch.load(rec,map_location='cpu',weights_only=False,mmap=True);Hk,H=R['Hk'],R['H'];CPU=C.CPU;U0=torch.tensor(np.load('/SSD/actquant_rloop/E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]);K=128;V=128
    A,W6=law_inputs();plans={w:torch.load(f'/SSD/actquant_rloop/E-0194/U{w}.pt',map_location='cpu',weights_only=False)['plan'] for w in(6,4)};last=W6
    hs=[(j,h) for x in range(PT*ST,768,ST*OF) for j,h in[divmod(x,32)]];jobs=[(j,h,w,a) for j,h in hs for w in(6,4) if w>last[j,h] for a in ARMS];n=len(jobs);hh=[(j,h) for j,h,_,_ in jobs];bits=torch.tensor([w for *_,w,_ in jobs])
    wt=torch.stack([torch.as_tensor(np.asarray(plans[w][k][1])).float()[h] for j,h,w,_ in jobs for k in[sorted(plans[w])[j]]]);co=torch.tensor(np.stack([A[w,a][j,h] for j,h,w,a in jobs]),dtype=torch.float32)      # ah bh ch x kap
    U=torch.stack([U0[j,h,:,:8] for j,h in hh]);I=RP.prep(R['inputs'],hh,Hk,H,CPU,R['layers'][0]['l2']);cod=RD.CodecD(CPU);psi=cod.psi(hh,CPU);deq=lambda c,s:c.view(torch.float8_e4m3fn).float()*s[...,None]
    O=torch.stack([R['init'][j]['O0'][x] for j,x in hh]).float();P=torch.stack([deq(R['init'][j]['qp'][:,x],R['init'][j]['qps'][:,x]) for j,x in hh]);Q=torch.stack([deq(R['init'][j]['qv'][:,x],R['init'][j]['qvs'][:,x]) for j,x in hh]);T0=R['init'][0]['TT0'];O=cod.q(O,bits,wt,torch.full((n,),T0-1),psi)[0]
    G=torch.zeros(n,4,4,dtype=torch.float64);hit=torch.zeros(n);N=min(R['T'],int(os.environ.get('N','100000')));kap=co[:,4,None,None];import time;t0=time.time();print('jobs',n,'writes',N,flush=True)
    for i in range(N):
        k,v,g,be=(I[z][i] for z in('k','v','a','b'));bk=be[:,None]*k;Rv=RP.fp8_rows(g[:,None,None]*(P-bk[:,None]*(k[:,None]*P).sum(-1,keepdim=True)));Y=O*(1+co[:,3,None,None]);AY=C.erase(Y,k,g,be);E=Rv[:,0,:,None]*Q[:,0,None];T=AY+E;t=torch.full((n,),T0+i)
        dec,z0,rf,c=cod.q(T,bits,wt,t,psi);X,z,dec,h_=C.comp_ref(T,C.correction(T,Y,k,g,be,co[:,:3]),z0,rf,c,bits,torch.zeros(n,1,1),kap,.05);X,dec=X.float(),dec.float();hit+=h_
        qm,u=RD.levels(bits);sp=rf*c;e0=dec-X;za=z+u*torch.where((e0<0)==(sp>0),1.,-1.);ok=(za.abs()<=qm)&(sp!=0)&(e0!=0);fl=R9.rsr(e0,sp*za-X,ok,U,torch.full((n,),32.));On=torch.where(fl,sp*za,dec)
        if i>=16: A0=C.erase(O,k,g,be);G+=C.gram(O,A0-O,E,On-(A0+E))
        P=torch.cat([Rv[:,1:],RP.fp8_rows(bk)[:,None]],1);Q=torch.cat([Q[:,1:],RP.fp8_rows(v)[:,None]],1);O=On
        if i in(9,99): print(i,round(time.time()-t0,1),'s',flush=True)
    np.savez(out,gram=G.numpy(),jobs=np.array([(j,h,w,'ufsgh'.index(a)) for j,h,w,a in jobs]),hit=hit.numpy()/N,co=co.numpy());print('written',out,round(time.time()-t0),'s')
