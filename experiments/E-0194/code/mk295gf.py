"""mk295gf.py [run] (= mk295g.py with the endpoint fitted, partner p145: 88 KV blocks, not 89) (host): settled baseline GGA+PW state + fixed KV split (G) on the counters at the user's cap .60 (step 295; at .50 its plan is all 2 bit = arm XFH but for our write constants). One KV width: the widest that holds p + 7,424 tokens beside an all-2-bit state (as mk212.py), the state plan by their DP on the bytes left. From arm C of step 268 (GGA+PW codec, nearest, 8-bit state, KV 2)
Reading: right % of the 420 lines, X - G paired, told as measured; the static row of charter D1 (a)"""
import json,os,sys,numpy as np,sched179 as S,mk179 as K9
SP=K9.SP+'/';H=os.path.dirname(os.path.abspath(__file__));BL={4:1114112,3:851968,2:589824};by=lambda w:96+sum(K9.c(int(v)) for v in w)
d=json.load(open(SP+'q179t68C.json'));M=json.load(open(SP+'q179t69XK.json'))['rows'][0]['meta']['M'];p=len(d['rows'][0]['prompt_ids']);q=(p+7424)//128;room=lambda b:M-S.WIN-q*BL[b]
kv=max(b for b in BL if room(b)>=by([2]*768));g=np.asarray(S.gga(room(kv)));print({k:v for k,v in d.items() if k!='rows'},{k:v for k,v in d['rows'][0]['meta'].items() if k not in('gold',)},d['rows'][0]['rid'],'\nKV',kv,'state mean',g.mean().round(3),dict(zip(*[v.tolist() for v in np.unique(g,return_counts=True)])),'bytes',by(g),'left',room(kv)-by(g))
if 'run' in sys.argv:
    json.dump({'G79t60f':g.tolist()},open(H+'/wid295f.json','x'));d.update(plan='G79t60f',pb=by(g));x0=json.load(open(SP+'q179t69XK.json'))['rows']
    for r,y in zip(d['rows'],x0):
        assert r['prompt_ids']==y['prompt_ids'] and r['seed']==y['seed'];m=r['meta'];r['rid']=r['rid'].rsplit('_',1)[0]+'_79t95GKf';m.update(arm='d79t95GKf',label='step295',M=M,kvw=kv,plan='G79t60f',state=by(g))
    print('holds',{max(K9.walk(r,p+12288))-p for r in d['rows'][:2]});json.dump(d,open(SP+'q179t95GKf.json','x'))
