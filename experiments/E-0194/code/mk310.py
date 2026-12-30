"""mk310.py (host): STEP 310: KOR logic at cap .60, the user's other settled cap: arm X (as mk306t.py, .50) on the same items, seeds and limits; names q179km{4,8,6}X; the rivals N, A, H, I then by mk306r.py km4 km8 km6. Part of the proposed main table (maths, puzzles, KOR logic; proposed to the user 12-30 19:45).
Told as whole right rate, ended %, right among ended, X - each rival paired over items, 95 %; no verdict on content (which texts end is chosen by the arm)"""
import json,mk268 as M,sched179 as S,mk179 as K9,mk300f as F,mk304 as A
from verify179 import walk
SP=A.SP;st,kv,_=F.old_prices();m=S.menu(A.H+'/cells_all.npz',[]);J=lambda t:json.loads(json.dumps(t));memo={}
for k in '486':
    d=json.load(open(SP+f'q179kl{k}X.json'))
    for r in d['rows']:
        p,L=len(r['prompt_ids']),r['n_end'];full=K9.UB+K9.WIN+((p+L)//128)*K9.kvb(1,[4]*64);assert r['meta']['M']==int(.5*full);c=int(.6*full)
        if (p,c) not in memo: e,end=S.solve('Q',c,p,L,st,kv,m,0);t=J(S.table(e,'Q'));walk(J(t),p,p+L,c,every=False);memo[p,c]=t,end-p
        r['meta'].update(M=c,tab=memo[p,c][0],label='step310')
    json.dump(d,open(SP+f'q179km{k}X.json','x'));print(k,len(d['rows']),'hold',min(v[1] for v in memo.values()))
