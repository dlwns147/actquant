"""mk324.py (host): step 324 specs pi324_KEY_i (hy324.py): the 8 set A texts of h1r7 (2 a spec) and tinyr (4 a spec), T 3,072; top = dearest head at 4 bit by the stored-path price on that very text. Rules: plan.md line 1, frozen 12-31 08:17"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
for K,m in(('h1r7',2),('tinyr',4)):
    top={}
    for i in range(4):
        z=np.load(D+f'E-0194/b/pr322l_{K}_{i}.jsonl.price.npz')
        for t,r in enumerate(z['rids']):
            p=np.mean([.5*z[f'sp_{t}_{d}'][:,:,0,2].astype(float).sum(-1)**2 for d in range(8)],0);top[str(r)]=[int(q) for q in np.unravel_index(p.argmax(),p.shape)]
    s=[json.load(open(D+f'E-0191/specs/hy322a_{K}_{i}.json')) for i in range(4)];R=[r for q in s for r in q['rows']];assert len(R)==8;R.sort(key=lambda r:r['rid'].startswith('cnt'))
    for i in range(0,8,m): json.dump(dict(model=s[0]['model'],T=3072,rows=[dict(rid=r['rid'],prompt_ids=r['prompt_ids'],gen=r['gen'],top=top[r['rid']]) for r in R[i:i+m]]),open(D+f'E-0191/specs/pi324_{K}_{i//m}.json','x'));print(K,i//m,[(r['rid'],len(r['gen']),top[r['rid']]) for r in R[i:i+m]])
