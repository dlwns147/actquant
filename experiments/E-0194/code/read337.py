"""read337.py (host): step 337, measured one-cut KL of the KV units (hy337.py) against the price the queue uses, Falcon-H1R-7B, the 8 texts of step 333.
Price of coding one unit's whole cache over the text = 1/2 sum over blocks (sum over query segments)^2 (as rates() has it), and beside it 1/2 (sum over blocks and segments)^2, mean over 8 draws, same texts.
FROZEN 12-31 13:3x before output: over all 176 units, at 3 and 2 bit: rank >= .95 AND median measured / price of the upper half within [.5, 2] = the KV price is right for single cuts; else the KV price is what to repair (the error summed before squaring, as for the state, is the first candidate, told here). Rate of state against KV: median ratio measured / price of the KV units over that of the state heads (1.02 at 4 bit, .88 at 2 bit, step 333) outside [.5, 2] = the common rate is wrong"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';pr={}
for n in range(8):
    z=np.load(D+f'pr328_h1r7_{n}.jsonl.price.npz')
    for i,t in enumerate(z['rids']): pr[str(t)]=(z,i)
M,A,B,T=[],[],[],[]
for n in range(8):
    q=np.load(D+f'm333_h1r7_{n}.jsonl.kv1.npz');t=str(q['rids'][0]);z,i=pr[t];tk=float(q['T_0']);M.append(q['kl_0']/tk);y=[z[f'kv_{i}_{d}'].astype(float) for d in range(8)];A.append(np.mean([.5*(v.sum(4)**2).sum(-1) for v in y],0)/tk);B.append(np.mean([.5*v.sum((4,5))**2 for v in y],0)/tk);T.append(t)
M,A,B=(np.array(x) for x in(M,A,B));rk=lambda a:np.argsort(np.argsort(a.ravel()));co=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1];ok=[]
for w,b in enumerate((4,3,2)):
    m,a,c=(x.mean(0)[...,w] for x in(M,A,B));u=m>np.median(m);ra,rc=np.median((m/a)[u]),np.median((m/c)[u]);h=[M[k::2].mean(0)[...,w] for k in(0,1)]
    print(f'{b} bit: summed KL a token measured {m.sum():.5f}, price blocks apart {a.sum():.5f}, all together {c.sum():.5f} | rank {co(m,a):.3f}, {co(m,c):.3f}, halves of the measurement {co(*h):.3f} | median measured / price (upper half) {ra:.2f}, {rc:.2f} | within [.5, 2] {np.mean(((m/a)[u]>=.5)&((m/a)[u]<=2)):.2f}, {np.mean(((m/c)[u]>=.5)&((m/c)[u]<=2)):.2f}')
    print('    K / V measured',m[:,0].sum().round(5),m[:,1].sum().round(5),'price',a[:,0].sum().round(5),a[:,1].sum().round(5),'| rank inside K %.3f, V %.3f'%(co(m[:,0],a[:,0]),co(m[:,1],a[:,1])),'| dearest units (layer, role, head)',[tuple(int(x) for x in np.unravel_index(k,m.shape)) for k in np.argsort(-m.ravel())[:4]])
    if b<4: ok.append(co(m,a)>=.95 and .5<=ra<=2)
for k,t in enumerate(T): print('  ',t,'measured at 4 3 2',M[k].sum((0,1,2)).round(5).tolist(),'price',A[k].sum((0,1,2)).round(5).tolist())
print('FROZEN:','KV PRICE RIGHT for single cuts' if all(ok) else 'KV PRICE TO BE REPAIRED')
