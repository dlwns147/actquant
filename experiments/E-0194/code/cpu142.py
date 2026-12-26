"""cpu142.py [REC ..] (container, CPU): the law of the 8-bit codec with constants U8h and U8u in the torch reference of the deployed write (scales, nearest codes, cmp191.comp_ref, RSR, FP8 queue), closed loop on recorded inputs (E-0187/out/rec), every 4th head; law fitted from writes >= 16 as brn11 / cmp191.replay. PASS if each law is its target within .002 (heads of the constants' list left out) and the brake never fires"""
import sys,time,numpy as np,torch
P='/SSD/actquant_rloop/work/rloop/experiments/';sys.path[:0]=[P+'E-0191/code'];A='/SSD/actquant_rloop/';args=sys.argv[1:];sys.argv=['cmp191.py','import']
src=open(P+'E-0191/code/cmp191.py').read();src=src[:src.index("# ---------------------------------------------------------------- driver")];C={'__name__':'c','__file__':P+'E-0191/code/cmp191.py'};exec(compile(src,'cmp191_part','exec'),C)
import replay190 as R9,replay187 as RP,replay187d as RD;torch.set_grad_enabled(False);cp=torch.device('cpu');pl=torch.load(A+'E-0194/U8.pt',map_location='cpu',weights_only=False)['plan'];hs=[(j,h) for j in range(24) for h in range(j%4,32,4)];n=len(hs);ix=tuple(np.array(hs).T);UT=torch.tensor(np.load(A+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]);U=torch.stack([UT[j,h,:,:8] for j,h in hs]);bits=torch.full((n,),8);w=torch.stack([torch.as_tensor(np.asarray(pl[j][1]))[h].float() for j,h in hs]);cod=RD.CodecD(cp);psi=cod.psi(hs,cp);deq=lambda c,s:c.view(torch.float8_e4m3fn).float()*s[...,None];bad=0
Z={k:np.load(A+f'E-0191/out/coef/{k}_cmp.npz') for k in('U8h','U8u')};tgt=Z['U8h']['target'][ix];on=(np.abs(np.stack([Z['U8h'][x][ix] for x in('ah','bh','ch')])).sum(0)>0)
for rec in args or['rec_cal_00.jsonl.rec_c012T_R0.pt']:
    R=torch.load(A+'E-0187/out/rec/'+rec,map_location='cpu',weights_only=False,mmap=True);I=RP.prep(R['inputs'],hs,R['Hk'],R['H'],cp,R['layers'][0]['l2']);T0=R['init'][0]['TT0'];L={}
    for nm,z in Z.items():
        h=torch.tensor(np.stack([z[x][ix] for x in('ah','bh','ch')],-1),dtype=torch.float32);O=torch.stack([R['init'][j]['O0'][x] for j,x in hs]).float();p=torch.stack([deq(R['init'][j]['qp'][:,x],R['init'][j]['qps'][:,x]) for j,x in hs]);Q=torch.stack([deq(R['init'][j]['qv'][:,x],R['init'][j]['qvs'][:,x]) for j,x in hs]);G=torch.zeros(n,4,4,dtype=torch.float64);hit=0;t0=time.time()
        for i in range(R['T']):
            k,v,g,be=(I[x][i] for x in('k','v','a','b'));bk=be[:,None]*k;Rv=RP.fp8_rows(g[:,None,None]*(p-bk[:,None]*(k[:,None]*p).sum(-1,keepdim=True)));a=C['erase'](O,k,g,be);T=a+Rv[:,0,:,None]*Q[:,0,None];_,z0,rf,c=cod.q(T,bits,w,torch.full((n,),T0+i),psi)
            X,q,dec,b=C['comp_ref'](T,C['correction'](T,O,k,g,be,h),z0,rf,c,bits,torch.zeros(n,1,1),float(z['kap']),float(z['tau']));hit+=int(b.sum());sp=rf*c;e0=dec-X;za=q+torch.where((e0<0)==(sp>0),1.,-1.);alt=sp*za;ok=(za.abs()<=127)&(sp!=0)&(e0!=0);N=torch.where(R9.rsr(e0,alt-X,ok,U,torch.full((n,),32.)),alt,dec)
            if i>=16: G+=C['gram'](O,a-O,T-a,N-T)
            p=torch.cat([Rv[:,1:],RP.fp8_rows(bk)[:,None]],1);Q=torch.cat([Q[:,1:],RP.fp8_rows(v)[:,None]],1);O=N
            if time.time()-t0>115: break
        L[nm]=C['fitlaw'](G).numpy();print(f'[cpu142] {rec} {nm}: {i+1} writes, {n} heads, brake {hit}, {time.time()-t0:.0f} s; |law - target U8h| over {on.sum()} heads, a b c: sum {np.abs(L[nm]-tgt)[on].sum(0).round(3).tolist()} median {np.median(np.abs(L[nm]-tgt)[on],0).round(5).tolist()} largest {np.abs(L[nm]-tgt)[on].max(0).round(4).tolist()}',flush=True)
        if nm=='U8h': d=np.abs(L[nm]-tgt);d[~on]=0;y=np.argwhere(d>.002);bad+=len(y)+hit;print('   over .002:',[(hs[r],NM,L[nm][r].round(4).tolist(),tgt[r].round(4).tolist()) for r,NM in y[:12].tolist()])
print('[cpu142]','PASS' if not bad else 'see above: '+str(bad))
