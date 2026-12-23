"""score10b.py PLAN...: step 10b (plan.md), written before output. Sums pooled over texts; class medians; text bootstrap 1,000. Also the per-layer medians, for the question which heads differ between plans"""
import json, sys, numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; o={}
def q(gr,ct,qe):
    X=gr[...,:3,:3]; y=gr[...,:3,3]; d=np.sqrt(np.maximum(np.einsum('...ii->...i',X),1e-300)); R=X/d[...,None]/d[...,None,:]; ok=np.linalg.eigvalsh(np.nan_to_num(R))[...,0]>1e-6; co=np.full(y.shape,np.nan); co[ok]=np.linalg.solve(R[ok],(y/d)[ok][...,None])[...,0]/d[ok]
    et=y.sum(-1); T=X.sum(-1); f={n:co[...,i] for i,n in enumerate(('a_M0','b_decay','c_exit'))}; f.update({'share_'+n:co[...,i]*T[...,i]/et for i,n in enumerate(('M0','decay','exit'))})
    f['fit_r2']=(co*y).sum(-1)/gr[...,3,3]; f['exit_alone']=y[...,2]/X[...,2,2]; f['decay_alone']=y[...,1]/X[...,1,1]; f['exit_energy']=X[...,2,2]/qe[...,6]; f['decay_energy']=X[...,1,1]/qe[...,6]; f['g']=qe[...,5]/qe[...,6]; f['eps']=gr[...,3,3]/qe[...,6]
    c=ct[...,1]/ct[...,2]; f['content_c']=c; f['content_r']=ct[...,0]/ct[...,1]; f['noise_share']=(et-c*ct[...,0])/et; f['queue_share_gain']=qe[...,0]/qe[...,1]; f['queue_share_energy']=qe[...,3]/qe[...,4]; return f
for p in sys.argv[1:]:
    z=np.load(D+f'vsp_{p}.jsonl.gain.npz'); S=[z[k].astype(float) for k in ('gram','ct','qe')]; n=len(S[0]); f=q(*[s.sum(0) for s in S]); g=f['g']; o[p]={}; rk=z['rk'].max(0)[...,0]; print('##',p,int(z['n']),'rank-one check, sqrt pct 50 95 100',np.sqrt(np.percentile(rk,(50,95,100))).round(5))
    B=[q(*[s[ix].sum(0) for s in S]) for ix in (np.random.default_rng(i).integers(0,n,n) for i in range(300))]
    for name,lo,hi in (('2-bit class 3-20 %',.03,.2),('0.3-3 %',.003,.03),('< 0.3 %',0,.003)):
        k=(-g>=lo)&(-g<hi); r=dict(heads=int(k.sum()))
        for v in f: r[v]=[round(float(x),4) for x in (np.nanmedian(f[v][k]),*np.percentile([np.nanmedian(b[v][k]) for b in B],(2.5,97.5)))]
        r['verdicts']=dict(new_lost=r['c_exit'][0]<=-.2 and r['c_exit'][2]<0,failed_decay=r['b_decay'][0]<=-.2 and r['b_decay'][2]<0,old_lost=r['share_M0'][0]>=.8,step9='REPLACES NOISE' if r['noise_share'][0]>=.8 and abs(r['content_r'][0])<=.2*abs(r['g'][0]) else 'FORGETS' if r['noise_share'][0]<=.2 else 'BOTH')
        o[p][name]=r; print(' ',name); [print('    ',x,y) for x,y in r.items()]
    o[p]['layer']={v:np.nanmedian(f[v],1).round(4).tolist() for v in ('g','a_M0','b_decay','c_exit','content_r')}
json.dump(o,open('experiments/E-0191/results/step10b.json','w'),indent=1)
