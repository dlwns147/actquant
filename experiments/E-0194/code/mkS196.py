"""mkS196.py (host): arm S of step 196 = 2611.38968 (one uniform state width + one uniform KV width, least loss of its own grid that fits the cap) with the PW write queue every arm has (user 12-28 08:3x). = arm G's codec, driver and specs (nearest + PW, KV 2 bit rotated KIVI), only the state plan is uniform.
Only .60 N4 (4 bit) and N8 (6 bit) are new: at .50 all lengths (2 bit) and at .60 N16 (8 bit) arm G's plan IS this uniform plan. wid196.json -> plan files: mkplan196.py. Limit: the grid's losses were measured without PW; the largest width that fits was least loss there"""
import json,os,sched179 as S
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';W={'a':('N4',4),'b':('N8',6)};g=json.load(open('wid179g.json'));assert all(set(g[f'G79{c}50'])=={2} for c in 'abc') and set(g['G79c60'])=={8}
json.dump({f'G79{c}60s':[w]*768 for c,(k,w) in W.items()},open('wid196.json','w'))
for c,(k,w) in W.items():
    M=S.cap(.6,k,0);by=lambda b:96+768*S.K9.c(b);ok=[b for b in S.LOSS if by(b)+S.WIN+S.LIM[k]//128*S.B2<=M];assert min(ok,key=S.LOSS.get)==w,(k,ok)
    for i in(0,1):
        d=json.load(open(SP+f'q179{c}60G{i}.json'));old=d['pb'];d.update(plan=f'G79{c}60s',pb=by(w))
        for r in d['rows']: m=r['meta'];assert r['rid'].count(f'_79{c}60G')==1 and m['state']==old;r['rid']=r['rid'].replace(f'_79{c}60G',f'_79{c}60S');m.update(arm=m['arm'][:-1]+'S',plan=d['plan'],state=d['pb'])
        f=SP+f'q179{c}60S{i}.json';t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t;open(f,'w').write(t);print(f'q179{c}60S{i}',d['plan'],d['pb'],len(d['rows']))
