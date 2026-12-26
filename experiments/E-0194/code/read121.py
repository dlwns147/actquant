"""read121.py (host): step 121, frozen reading in plan.md, written before any full output: growth of the log-odds change of sure answer tokens with the factor f, 55 heads against 57 controls; slip of injected against live"""
import glob,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';w=np.load(A+'E-0194/w116_m.npz');import json,os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import dp110 as DP
P={};N=None
for s in(1024,2048,3072,4096,5120,6144):
    pl={r['rid']:len(r['prompt_ids']) for r in json.load(open(A+f'E-0191/specs/t116_{s}.json'))['rows']}
    for f in sorted(glob.glob(A+f'E-0191/out/f/p121b_{s}_*.npz')):
        if 'tmp' in f: continue
        z=np.load(f);assert z['ok'],f;N=[str(n) for n in z['names']]
        for i,r in enumerate(map(str,z['rids'])):
            j=np.flatnonzero(w[r])+pl[r]-1-s;j=j[(j>=0)&(j<int(z['hor']))];P[r]=(z['lo'][i][:,j].astype(float),np.nanmean(z['kl'][i],-1))      # row, sure token
R=sorted(P);print('texts',len(R),'sure tokens',sum(P[r][0].shape[1] for r in R));assert len(R)==36 or 'part' in sys.argv
sg=lambda x:1/(1+np.exp(-x));X=lambda n:N.index(n);sq=np.array([((P[r][0]-P[r][0][0])**2).sum(1) for r in R]);nt=np.array([P[r][0].shape[1] for r in R]);mu=np.array([(P[r][0]-P[r][0][0]).sum(1) for r in R]);sl=np.array([100*(sg(P[r][0][0])-sg(P[r][0])).sum(1) for r in R]);kl=np.array([1e3*P[r][1] for r in R])
for n in N: i=X(n);print(f'{n:12s} V {sq[:,i].sum()/nt.sum():9.4f} mean {mu[:,i].sum()/nt.sum():+7.3f} | slip a text {sl[:,i].mean():6.1f}, texts over 20: {(sl[:,i]>20).sum()} | KL x 1000 {kl[:,i].mean():6.1f}')
g=np.random.default_rng(121);B=[np.arange(len(R))]+[g.integers(0,len(R),len(R)) for _ in range(4000)];q=lambda f:(lambda v:(v[0],*np.nanpercentile(v[1:],(2.5,97.5))))(np.array([f(b) for b in B]));F=lambda v:'%.2f [%.2f, %.2f]'%tuple(v);V=lambda n,b:sq[b,X(n)].sum()
z=np.load(A+'E-0194/q117.npz');W=DP.W
def bt(p): return np.searchsorted(W,np.load(next(f for f in(A+f'E-0194/b/n1{k}_{p}.jsonl.n103.npz' for k in('03','10')) if os.path.exists(f)))['bits'].ravel())
i7,hx=bt('I7'),bt('HX1017');db=lambda m:float((DP.HB[hx[m]]-DP.HB[i7[m]]).sum());by=db(z['q57'].ravel())/db(z['q55'].ravel())
gr={k:q(lambda b:V(f'I7_{k}_1.0',b)/16/V(f'I7_{k}_0.25',b)) for k in('all','55','57')};print('growth g = V(1) / 16 V(1/4), 1 = first order:',{k:F(v) for k,v in gr.items()},'at 1/2:',{k:round(V(f'I7_{k}_0.5',B[0])/4/V(f'I7_{k}_0.25',B[0]),2) for k in gr})
print('V 55 / 57 per byte:',{f:F(q(lambda b:by*V(f'I7_55_{f}',b)/V(f'I7_57_{f}',b))) for f in('0.25','0.5','1.0')},'less the error left at HX widths, f = 1:',F(q(lambda b:by*(V('I7_55_1.0',b)-V('HX_55_1',b))/(V('I7_57_1.0',b)-V('HX_57_1',b)))))
d=lambda a,b_:q(lambda b:sl[b,X(a)].mean()-sl[b,X(b_)].mean());live,inj=d('I7_live','HX_live'),d('I7_all_1.0','HX_all_1');f5,no=d('I7_55_1.0','HX_55_1'),d('I7_no55_1','HX_all_1');print('excess slip I7 - HX1017: live',F(live),'injected',F(inj),'| 55 alone',F(f5),'| I7 without the 55 - HX',F(no),'| writes only of the 55',F(d('I7_55_write','zero')),'conversion only',F(d('I7_55_conv','zero')))
J=lambda M,k:q(lambda b:(M[b,X('I7_all_1.0')]-M[b,X('I7_55_1.0')]-M[b,X('I7_no55_1')]+M[b,X('zero')]).sum()/k(b));print('ADDED after p60, interaction of the 55 with the rest: mean log-odds a token',F(J(mu,lambda b:nt[b].sum())),'(all',round(mu[:,X('I7_all_1.0')].sum()/nt.sum(),3),') | slip a text',F(J(sl,len)))
o=[]
if gr['55'][0]>=2 and gr['55'][1]>1 and gr['55'][0]>=2*gr['57'][0]: o.append('SIZE')
if live[1]>0:
    if inj[0]<live[0]/2: o.append('FEEDBACK')
    if f5[0]<inj[0]/2 and no[0]<inj[0]/4: o.append('COMPANY')
else: print('live switch: no excess slip shown, only g is read')
print('FROZEN:',' + '.join(o) or 'OPEN')
