"""read345b.py (host): step 345 by 1,000-token windows (p174, written 12-31 16:0x before any output of 345): does a part's KL GROW with the text? Diagnosis beside read345.py, whose frozen verdict stands.
Six natural texts, m nats a token pooled; growth = last 2,000 tokens of the reach / first 2,000. An arm removes the build-up if its growth is <= half of E8's; an arm that is below E8 early (first 2,000) and keeps E8's growth leaves the drift."""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';pl=json.load(open('../plan328_h1r7_a50.json'));A={}
for i in range(8):
    z=np.load(D+f'rq345_h1r7_{i}.jsonl.kl.npz');t=str(z['rids'][0]);r=pl[t]['reach']['SP'];q=dict(zip(json.loads(str(z['names'][0])),z['kl'][0]))
    if t[:3]=='cnt': continue
    q['SP']=(lambda y:dict(zip(json.loads(str(y['names'][0])),y['kl'][0]))['SP'])(np.load(D+f'rq338_h1r7_a50_{i}.jsonl.kl.npz'))
    for a,v in q.items(): v=v[:r].astype(float);A.setdefault(a,[]).append([1e3*v[k:k+1000].mean() for k in range(0,8000,1000)]+[1e3*v[:2000].mean(),1e3*v[-2000:].mean()])
for a,v in A.items(): v=np.mean(v,0);print(f'{a:6}',v[:8].round(2).tolist(),'first / last 2,000: %.2f %.2f growth x %.1f'%(v[8],v[9],v[9]/max(v[8],1e-9)))
