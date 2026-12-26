"""read131.py (host): step 131, frozen reading in plan.md, written before any output: excess slip I7 - HX1017 a text: injected, injected + live KV, live x 3; per-text correlation beside the live-live ceiling"""
import glob,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';w=np.load(A+'E-0194/w116_m.npz');import json,os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import dp110 as DP
P={};N=None
for s in(1024,2048,3072,4096,5120,6144):
    pl={r['rid']:len(r['prompt_ids']) for r in json.load(open(A+f'E-0191/specs/t116_{s}.json'))['rows']}
    for f in sorted(glob.glob(A+f'E-0191/out/f/p131_{s}_*.npz')):
        if 'tmp' in f: continue
        z=np.load(f);assert z['ok'],f;N=[str(n) for n in z['names']]
        for i,r in enumerate(map(str,z['rids'])):
            j=np.flatnonzero(w[r])+pl[r]-1-s;j=j[(j>=0)&(j<int(z['hor']))];P[r]=(z['lo'][i][:,j].astype(float),np.nanmean(z['kl'][i],-1))      # row, sure token
R=sorted(P);print('texts',len(R),'sure tokens',sum(P[r][0].shape[1] for r in R));assert len(R)==36 or 'part' in sys.argv
sg=lambda x:1/(1+np.exp(-x));X=lambda n:N.index(n);sq=np.array([((P[r][0]-P[r][0][0])**2).sum(1) for r in R]);nt=np.array([P[r][0].shape[1] for r in R]);mu=np.array([(P[r][0]-P[r][0][0]).sum(1) for r in R]);sl=np.array([100*(sg(P[r][0][0])-sg(P[r][0])).sum(1) for r in R]);kl=np.array([1e3*P[r][1] for r in R])
for n in N: i=X(n);print(f'{n:12s} V {sq[:,i].sum()/nt.sum():9.4f} mean {mu[:,i].sum()/nt.sum():+7.3f} | slip a text {sl[:,i].mean():6.1f}, texts over 20: {(sl[:,i]>20).sum()} | KL x 1000 {kl[:,i].mean():6.1f}')
E_=lambda k:np.stack([sl[:,X('I7_'+a)]-sl[:,X('HX_'+a)] for a in k]);LV=E_(('live','live_b','live_c'));IN=E_(('inj','inj99'));KV=E_(('kv','kv99'));G=np.random.default_rng(0).integers(0,len(R),(10000,len(R)))
ci=lambda d:'%.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[G].mean(1),(2.5,97.5)));l,a,k=LV.mean(0),IN.mean(0),KV.mean(0);lo=lambda d:np.percentile(d[G].mean(1),2.5)
print('excess I7 - HX1017 a text: live',ci(l),[ci(x) for x in LV],'| injected',ci(a),[ci(x) for x in IN],'| + live KV',ci(k),[ci(x) for x in KV]);print('injected / live',round(a.mean()/l.mean(),2),np.percentile(a[G].mean(1)/l[G].mean(1),(2.5,97.5)).round(2),'| KV step',ci(k-a),'| state feedback',ci(l-k))
co=lambda x,y:np.corrcoef(x,y)[0,1];cc=[co(LV[i],LV[j]) for i,j in((0,1),(0,2),(1,2))];print('per text: live-live',np.round(cc,2),'| injected-injected',round(co(*IN),2),'| kv-kv',round(co(*KV),2),'| injected-live',np.round([co(x,y) for x in IN for y in LV],2),'| kv-live',np.round([co(x,y) for x in KV for y in LV],2),'| means',round(co(a,l),2),round(co(k,l),2))
print('FROZEN:',' + '.join([n for n,t in(('INJECTION SERVES',a.mean()/l.mean()>=.67),('KV COMES FIRST',lo(k-a)>0),('STATE FEEDBACK',lo(l-k)>0)) if t]) or 'OPEN','|','no score can name the text' if np.mean(cc)<.3 else 'texts repeat')
