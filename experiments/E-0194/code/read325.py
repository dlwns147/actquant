"""read325.py KEY (host): step 325, reading frozen in hy325.py; written 12-31 09:17 before any Falcon-H1R output"""
import json,sys,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';K=sys.argv[1];M={};B={}
for i in range(4):
    z=np.load(D+f'E-0194/b/hy322a_{K}_{i}.jsonl.kl.npz');s=json.load(open(D+f'E-0191/specs/hy322a_{K}_{i}.json'))
    for r,k in zip(s['rows'],z['kl']): M[r['rid']]={b:float(k[j].mean()) for j,(b,p) in enumerate(s['arms']) if p==9}
    z=np.load(D+f'E-0194/b/pr322l_{K}_{i}.jsonl.price.npz')
    for t,r in enumerate(z['rids']): B[str(r)]=np.mean([.5*z[f'sp_{t}_{d}'][:,:,0].astype(float).sum(-1)**2/3069 for d in range(8)],0)
n=a=b=0;R={}
for p in sorted(glob.glob(D+f'E-0194/b/pi324_{K}_*.jsonl.cl.json')):
    for t,x in json.load(open(p)).items():
        n+=1;r=x['R'];R[t]=x;m=M[t][4];o,c=r['all|4|open'],r['all|4|closed'];a+=.5<=c/m<=2;b+=o/c<1.5 and o/m>=2 and c/m>=2
        print(f"{t} 4 bit: measured {m:.4g} | open {o:.4g} ({o/m:.2f}x) | closed {c:.4g} ({c/m:.2f}x) | 3 bit measured {M[t][3]:.4g} open {r['all|3|open']:.4g} closed {r['all|3|closed']:.4g} | L0 {r['L0|4|open']:.3g}, L0-4 {r['L0-4|4|open']:.3g} / {r['L0-4|4|closed']:.3g}, L5- {r['L5-|4|open']:.3g} / {r['L5-|4|closed']:.3g}")
        l=x['layers']['4'];print('   closed / open norm by layer (geometric mean) %.2f, smallest %.2f, cosine median %.2f'%(np.exp(np.mean([np.log(v[0]) for v in l.values()])),min(v[0] for v in l.values()),np.median([v[1] for v in l.values()])))
        s=x['single4'];H=max(int(k.split(',')[1]) for k in s)+1;v=np.array([[s[f'{i},{h}'] for h in range(H)] for i in range(5)]);q=B[t][:5,:,2];from scipy.stats import spearmanr as sp
        print('   single heads, layers 0-4: sum %.3g, dearest %s | stored-path price / measured, sum %.2f, dearest measured head %.2f, rank %.2f'%(v.sum(),[(tuple(int(y) for y in np.unravel_index(k,v.shape)),float('%.3g'%v.ravel()[k])) for k in np.argsort(-v.ravel())[:4]],q.sum()/v.sum(),q.ravel()[v.argmax()]/v.max(),sp(q.ravel(),v.ravel())[0]))
print(f'FROZEN, {n} texts: (A) closed / measured in [.5, 2]: {a} (6 of 8 asked) | (B) closed within 1.5 of open, both >= 2 x measured: {b}')
