"""score13.py: step 13 (plan.md), written before output"""
import json, numpy as np, importlib.util, sys
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/'; sys.argv=['x']; sp=importlib.util.spec_from_file_location('m','experiments/E-0191/code/mklin.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); o={}
for p in ('HX1017','DB7'):
    z=np.load(R+f'out/rep/vsp_{p}.jsonl.gain.npz'); G=z['gram'].astype(float); q=z['qe'].astype(float).sum(0); g=q[...,5]/q[...,6]; y=np.load(R+f'out/rep/vot_{p}.jsonl.gain.npz'); O=y['gram'].astype(float); K=y['src'].astype(str); base=m.fit(G.sum(0))[0]
    two=(-g>=.03)&(-g<.2); slow=(-g>=0)&(-g<.003); ok=(np.abs(base)<1).all(-1); S={'maths, group %d of 4'%i:m.fit(G[4*i:4*i+4].sum(0))[0] for i in range(4)}; S.update({k:m.fit(O[K==k].sum(0))[0] for k in dict.fromkeys(K)}); o[p]={}; print('##',p,'maths medians: 2-bit a %.4f, slow b %.3f c %.3f'%(np.median(base[two][:,0]),*np.median(base[slow][:,1:],0)))
    for n,c in S.items():
        s=slow&ok&(np.abs(c)<1).all(-1); r=dict(a_2bit=float(np.median(c[two][:,0])/np.median(base[two][:,0])),b_slow=float(np.median(c[slow][:,1])/np.median(base[slow][:,1])),c_slow=float(np.median(c[slow][:,2])/np.median(base[slow][:,2])),r_b=float(np.corrcoef(c[s][:,1],base[s][:,1])[0,1]),r_c=float(np.corrcoef(c[s][:,2],base[s][:,2])[0,1]))
        r['same']=bool(all(.75<=r[x]<=1.33 for x in ('a_2bit','b_slow','c_slow')) and min(r['r_b'],r['r_c'])>=.9); o[p][n]={x:(round(v,3) if not isinstance(v,bool) else v) for x,v in r.items()}; print('  ',n,o[p][n])
json.dump(o,open('experiments/E-0191/results/step13.json','w'),indent=1)
