"""mk295.py [run] (host): step 295 (review 1230-0945 D2, charter D1 (a)): does lowering GRADUALLY keep content better than the same end plan from the start? The 100 counter texts of steps 268 / 269b (output length set by the task, content graded), settled caps .50 (H) and .60 (K), one sample as X.
 F = X's OWN widths at the last token the cap or the task lets it reach (state heads and KV units), all taken at the first multiple of 128 after the prompt and never changed: the best static plan our score knows. Same codec, KV code, cap, seeds, reach as X; only the TIME of the cuts differs. .50: every unit at 2 bit, which is also the GGA+PW fixed split at that cap; .60: the plan in force at p + 7,424 (longest true answer 7,031; X writes 7,140 on average)
FROZEN before any output (grade295.py): right % of the 420 required lines, X - F paired over texts. GRADUAL PAYS IN CONTENT if the 95 % lower end > 0 at a cap and the point is >= 3; NOTHING if the upper end < 3; else OPEN. An ablation of our own method, told as such; no baseline of others is replaced
Forecast (lead): .50 X far above (F's KV is 2 bit from the start and a 2-bit state left out 93 % of lines in step 266): + 40 to 60; .60 +5 to +20"""
import json,os,sys,numpy as np,sched179 as S,mk179 as K9
from verify179 import walk
SP=K9.SP+'/';H=os.path.dirname(os.path.abspath(__file__));J=lambda t:json.loads(json.dumps(t));x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(H+'/cells_all.npz',[])
for c in 'HK':
    d=json.load(open(SP+f'q179t69X{c}.json'));M=d['rows'][0]['meta']['M'];p=len(d['rows'][0]['prompt_ids']);assert all(r['meta']['M']==M and len(r['prompt_ids'])==p for r in d['rows'])
    E,e=S.solve('Q',M,p,12288,st,kv,m,0);assert J(S.table(E,'Q'))==d['rows'][0]['meta']['tab'];n0=(p//128+1)*128;L={}
    for n,k,i,w in E:
        if n<=p+7424 or c=='H': L[k,i]=w
    t=J(S.table([(n0,k,i,w) for (k,i),w in L.items()],'Q'));T=p+12288 if c=='H' else p+7424+128;y=walk(t,p,T,M,every=False);y0=walk(J(S.table(E,'Q')),p,p+12288,M,every=False)
    s=np.full(768,8);k=np.full(64,4)
    for (q,i),w in L.items(): (s if q=='s' else k)[i]=w
    print(c,'first cut at',n0,'prompt',p,'| state widths',{w:int((s==w).sum()) for w in(8,6,4,3,2)},'mean',s.mean().round(2),'| KV',{w:int((k==w).sum()) for w in(4,3,2)},'| holds',max(y)-p,'X',max(y0)-p)
    if 'run' in sys.argv:
        R=[]
        for r in d['rows']: r=J(r);r['rid']=r['rid'].rsplit('_',1)[0]+'_79t95XF'+c;r['meta'].update(arm='d79t95XF'+c,label='step295',tab=t);R.append(r)
        json.dump(dict({a:b for a,b in d.items() if a!='rows'},rows=R),open(SP+f'q179t95XF{c}.json','x'))
