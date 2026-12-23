"""look12.py: is the loss of a head specific to the text? per-text a, b, c (step 10b sums) for fixed head classes; needs no new run"""
import json, numpy as np, importlib.util, sys
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/'; sys.argv=['x']; sp=importlib.util.spec_from_file_location('m','experiments/E-0191/code/mklin.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
M={r['group']:r['meta'] for r in json.load(open(R+'specs/fGH_0.json'))['rows']}
for p in ('HX1017','DB7','W5S'):
    z=np.load(R+f'out/rep/vsp_{p}.jsonl.gain.npz'); G=z['gram'].astype(float); T=[str(x) for x in z['text']]; k=np.array([M[t]['task'] for t in T]); q=z['qe'].astype(float).sum(0); g=q[...,5]/q[...,6]
    C=np.stack([m.fit(x)[0] for x in G]); print('##',p,dict(zip(*np.unique(k,return_counts=True))))
    for n,s in (('2-bit class',(-g>=.03)&(-g<.2)),('slow (<0.3 %)',(-g>=0)&(-g<.003))):
        for i,v in enumerate(('old lost a','decay lost b','new lost c')):
            x=np.median(C[:,s,i],1); print(' ',n,v,'per text min / median / max',np.round((x.min(),np.median(x),x.max()),4),{t:round(float(np.median(x[k==t])),4) for t in np.unique(k)})
    S=[m.fit(G[k==t].sum(0))[0] for t in np.unique(k)]
    if len(S)==2: o=(np.abs(S[0])<1).all(-1)&(np.abs(S[1])<1).all(-1); print('  head by head r between tasks a b c',[round(float(np.corrcoef(S[0][o][:,i],S[1][o][:,i])[0,1]),3) for i in range(3)],int(o.sum()))
