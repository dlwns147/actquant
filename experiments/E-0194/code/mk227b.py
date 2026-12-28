"""mk227b.py (host): step 227, the two head sets of step 225 on the same given texts, BEFORE their free answers are read: gP = the 98 dear third-quarter heads at 3 bit, gQ = the same at 4 bit. The statistic that passes read227.py's frozen rule must place gP with the harmful and gQ with the harmless ones; then side_cal_hPhQ is read"""
import json
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
for a in 'PQ':
    d=json.load(open(SP+'gF1.json'));v=json.load(open(SP+f'h{a}1.json'))['rows'][0]['meta']['tab'][0]
    for x in d['rows']:
        t=x['meta']['tab'];k=[i for i,e in enumerate(t) if 'v' in e[1]];assert len(k)==1 and t[k[0]][0]>0;t[k[0]][1]['v']=v[1]['v'];x['rid']=x['rid'].replace('_227gF#','_227g'+a+'#');assert '_227g'+a in x['rid'];x['meta'].update(arm='s227g'+a)
    json.dump(d,open(SP+f'g{a}1.json','w'));print(a,len(d['rows']),v[1]['v'][0][0],len(v[1]['v'][0][2]),v[0],[e[0] for e in d['rows'][0]['meta']['tab']])
