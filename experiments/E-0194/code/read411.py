"""read411.py [411|412] (host): rules frozen in hy411b.py, hy412.py. 411: KL summed over the last 448 tokens; 412: whole text. Needs all 8 long texts"""
import sys,os,json,numpy as np,read377 as R
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';w=sys.argv[1];A='THGR' if w=='411' else 'IJ';R.CODE.update(T='all 2-bit heads at 1',H='half, first at 2 bit',G='half, last at 2 bit',R='half at random',I='2 more fits',J='8 more fits',P='plain')
Z=[];I=[]
for i in range(8):
    z=np.load(f'{D}rq{w}L_{i}.jsonl.kl.npz');N=json.loads(str(z['names'][0]));T=int(np.isfinite(z['wbar'][0]).sum());k=z['kl'][0].astype(float)[:,:T];Z.append(k[:,-448:] if w=='411' else k);I.append(str(z['rids'][0]))
    if w=='411': print(I[-1],'before n*, arm / P (must be 1)',[round(float(k[N.index(c+'/1'),:-448].sum()/k[N.index('P/1'),:-448].sum()),4) for c in A])
ix={a:i for i,a in enumerate(N)};X=np.stack([z.sum(1) for z in Z]);S=np.random.default_rng(0).multinomial(8,[1/8]*8,20000)@X;print('m nats a token',{a:round(1e3*X[:,ix[a]].sum()/sum(z.shape[1] for z in Z),3) for a in N});R.table('ARM / P/1',[(c,c+'/1','P/1') for c in A],X,S,ix)
if w=='411': R.table('which half',[('H/G','H/1','G/1'),('H/R','H/1','R/1'),('G/R','G/1','R/1')],X,S,ix);[print('  after n*, tokens',a,'to',b,{c:round(float(sum(z[ix[c+'/1'],a:b].sum() for z in Z)/sum(z[ix['P/1'],a:b].sum() for z in Z)),3) for c in A}) for a,b in((0,64),(64,128),(128,256),(256,448))]
else: [print('  quarter',q+1,{c:round(float(sum(z[ix[c+'/1'],z.shape[1]*q//4:z.shape[1]*(q+1)//4].sum() for z in Z)/sum(z[ix['P/1'],z.shape[1]*q//4:z.shape[1]*(q+1)//4].sum() for z in Z)),3) for c in A}) for q in range(4)]
