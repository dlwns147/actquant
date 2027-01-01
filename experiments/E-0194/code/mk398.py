"""mk398.py ARM.. [show] (host): step 398 = i31's branch 'on a second hybrid': Falcon-H1R-7B (Mamba-2 and attention in every layer, 44 x 24 state heads) on the interleaved counters, 20 counters, 720 lines, the 100 texts of step 322's gate, same seeds, cap .50 of (prompt + 14,336). Opened again because the gate had been read with a wrong line form (r5148 corrected): uncompressed 44.0 % of lines right, Qwen 53.9
ARMS, one engine (eng323.py), one state code (nearest, PW, once in 9 writes, all arms), one KV code:
 P4 P5 P6 PM-KVQ on a fixed GGA+PW state of mean 4 / 5 / 6 bit, P8 on the plain 8-bit state (settled rivals; no integer program: at .50 it has no solution on Qwen, here not checked, told)
 G2 THE METHOD (Og's form): one queue, state heads in GGA+PW's order at the bytes our prices give, KV units one at a time by our price
 F5 P5's state from the first token, KV one at a time by our price: F5 and P5 differ in nothing but how KV falls (cleaner than step 393, where the start differed)
FROZEN 2027-01-01 09:2x before output. right % of 720 lines, line form widened (read392b.form), texts resampled
 ROOM FIRST: P4 P5 P6 P8 run; uncompressed - best of them < 3 = no room here, the other two do not run
 CAUSE: F5 - P5 >= 1.9, 95 % above 0, and above 0 on the lines both wrote = cutting KV one unit at a time keeps content on a second hybrid too. Upper end < 1.9 = particular to Qwen
 METHOD: G2 - the best rival >= 1.9 with the simultaneous (98.75 %) interval above 0 = lead
Forecast (lead): room 8, F5 - P5 +3, G2 - best +3"""
import json,sys,numpy as np,sol322c as S
D=S.D;K='h1r7';T=14336;g=S.geo('tiiuae/Falcon-H1R-7B');NM=[f'pr328_{K}_{i}' for i in range(8)];s,k,c=(x.mean(0) for x in S.rates(NM));sp=[]
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3]=='sp_': x=z[q].astype(float);sp.append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
sp=np.mean(sp,0)[:,:,0];QS,QG=S.queue(g,sp,k),S.queue(g,c,0*k);G=json.load(open(D+f'E-0191/specs/gate322_{K}.json'))
st={'4':S.gga(g,c,4),'5':S.gga(g,c,5),'6':S.gga(g,c,6),'8':np.full((g['L'],g['H']),8)}
for a in [a for a in sys.argv[1:] if a!='show']:
    R=[];mm={}
    for x in G['rows']:
        if x['task']!='cnt': continue
        P=len(x['prompt_ids'])
        if P not in mm:
            cap=.5*S.full(g,P+T);p=S.plan(g,QS,P,T,cap) if a=='G2' else S.plan(g,QS,P,T,cap,st[a[1]],a[0]=='P')
            if a=='G2': p=S.follow(g,QG,p)
            assert S.check(g,p,P,T,cap)<=0;mm[P]=(cap,p)
        cap,p=mm[P];R.append(dict(id=x['rid'],group=x['rid'],prompt_ids=x['prompt_ids'],seed=x['seed'],max=T,cap=cap,plan={u:p[u] for u in('state','kv','ev','reach')}))
    p=mm[P][1];v=[r['plan']['reach'] for r in R];kv=[e for e in p['ev'] if e[1]=='k'];print(a,len(R),'rows, reach',min(v),int(np.mean(v)),max(v),'| cap MB %.1f'%(mm[P][0]/2**20),'| KV cuts',len(kv),'first at',min((e[0] for e in kv),default=None),'state cuts',len(p['ev'])-len(kv),'prompt',P)
    if 'show' not in sys.argv: json.dump(dict(model='/dev/shm/aqrl_hyb/'+K,stop=G['stop'],samp=G['samp'],slots=80,rows=R),open(D+f'E-0191/specs/an398_{a}.json','x'))
