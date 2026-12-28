"""mk219b.py (host): step 219, arm hE = hA + hB together (partner p108): do the gains of the two fastest quarters survive each other? Read in log odds (a floor or ceiling makes points non-additive by itself): hE against hA + hB - hR"""
import json
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
for s in '12':
    a,b=(json.load(open(SP+f'h{q}{s}.json')) for q in 'AB')
    for x,y in zip(a['rows'],b['rows']):
        assert x['group']==y['group'] and x['seed']==y['seed'] and x['hist']==y['hist'];t,u=x['meta']['tab'],y['meta']['tab'];assert t[0][0]==u[0][0]
        h=sorted(t[0][1]['v'][0][2]+u[0][1]['v'][0][2]);assert len(set(h))==384;t[0][1]['v']=[[2,8,h]];x['rid']=x['rid'].replace('_219hA#','_219hE#');x['meta']['arm']='s219hE'
    json.dump(a,open(SP+f'hE{s}.json','w'));print(s,len(a['rows']),a['rows'][0]['rid'])
