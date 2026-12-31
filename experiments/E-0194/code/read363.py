"""read363.py h1r7|nemo4b (host): step 363 (a), rules frozen in mk363.py; written before output"""
import json,sys,numpy as np
m=sys.argv[1];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);X=[];ids=[];E=[]
for i in range(8):
    z=np.load(D+f'rq363_{m}_{i}.jsonl.kl.npz');N=json.loads(str(z['names'][0]));v=np.nan_to_num(z['kl'][0]).astype(float);X.append(v.sum(1));ids.append(str(z['rids'][0]));print(ids[-1][:36],dict(zip(N,X[-1].round(2).tolist())))
    try: q=np.load(D+f'rq362_{m}_{i}.jsonl.kl.npz');E.append(X[-1][N.index('n8')]/np.nansum(q['kl'][0][json.loads(str(q['names'][0])).index('E8')].astype(float)))
    except FileNotFoundError: pass
X=np.array(X);S=W@X;print('parity n8 / E8 of step 360 by text',np.round(E,4))
for w in(8,6,4,3,2):
    a,b=N.index(f's{w}'),N.index(f'n{w}');r=S[:,a]/S[:,b];lo,hi=np.percentile(r,[.5,99.5]);p=X[:,a].sum()/X[:,b].sum();print(f'{w} bit: m nats a token nearest {1e3*X[:,b].sum()/8/v.shape[1]:.2f} stochastic {1e3*X[:,a].sum()/8/v.shape[1]:.2f}, s / n {p:.3f} [{lo:.3f}, {hi:.3f}] by text',(X[:,a]/X[:,b]).round(2).tolist(),'STOCHASTIC' if p<=.9 and hi<1 else 'NEAREST' if lo>1 else 'open')
