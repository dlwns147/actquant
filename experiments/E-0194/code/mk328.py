"""mk328.py = mk326.py on the prices taken again (step 325 d), rules unchanged; also told without the calibration items of sets A and B (p168).
mk326.py ARM.. [show] (host): step 326 = i21 (3), NATURAL ANSWERS on Falcon-H1R-7B, cap .50, ROOM FIRST; specs an326_ARM.json (eng323.py)
ITEMS all puzzles (109, length class 16,384) and KOR logic items (100, class 8,192) of the uncompressed gate (gate322_h1r7, one seed; chosen before any answer), same seeds; U = that gate, cut at the class length
ARMS here P4 P5 P6 = PM-KVQ on a fixed GGA+PW state of mean 4 / 5 / 6 bit (settled baselines). Ours (J old price, SP stored-path price, G2 GGA's head cost at SP's state bytes) only by name, after step 325 says which price
FROZEN 12-31 09:3x before output, as i21 (1), each class apart: not ended by the class length or by full memory = wrong; bootstrap over items. Room = U - best of P4 P5 P6 below 3 points = that class is closed for a score test. Told: 78 % of the uncompressed puzzles end (gate asked 85)"""
import json,sys,numpy as np,sol322c as S
D=S.D;K='h1r7';g=S.geo('tiiuae/Falcon-H1R-7B');NM=[f'pr328_{K}_{i}' for i in range(8)];s,k,c=(x.mean(0) for x in S.rates(NM));sp=[]
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3]=='sp_': x=z[q].astype(float);sp.append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
sp=np.mean(sp,0)[:,:,0];QJ,QS,QG=S.queue(g,s,k),S.queue(g,sp,k),S.queue(g,c,0*k);w={b:S.gga(g,c,b) for b in(4,5,6)};G=json.load(open(D+f'E-0191/specs/gate322_{K}.json'));AR=[a for a in sys.argv[1:] if a!='show']
for a in AR:
    R=[];mm={}
    for x in G['rows']:
        if x['task'] not in('zebra','kor'): continue
        T=16384 if x['task']=='zebra' else 8192;P=len(x['prompt_ids'])
        if (P,T) not in mm:
            cap=.5*S.full(g,P+T);p=S.plan(g,QS,P,T,cap,w[int(a[1])],True) if a in('P4','P5','P6') else S.plan(g,QJ,P,T,cap) if a=='J' else S.plan(g,QS,P,T,cap)
            if a=='G2': p=S.follow(g,QG,p)
            assert S.check(g,p,P,T,cap)<=0;mm[P,T]=(cap,p)
        cap,p=mm[P,T];R.append(dict(id=x['rid'],group=x['rid'],prompt_ids=x['prompt_ids'],seed=x['seed'],max=T,cap=cap,plan={u:p[u] for u in('state','kv','ev','reach')}))
    for t in('zebra','kor'): v=[r['plan']['reach'] for r in R if r['id'].startswith(t)];print(a,t,len(v),'rows, reach',min(v),int(np.mean(v)),max(v))
    if 'show' not in sys.argv: json.dump(dict(model='/dev/shm/aqrl_hyb/'+K,stop=G['stop'],samp=G['samp'],slots=80,rows=R),open(D+f'E-0191/specs/an328_{a}.json','x'))
