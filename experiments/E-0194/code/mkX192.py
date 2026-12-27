"""mkX192.py DIR (host): arm X = arm Y with every width open to every state head (cells_all.npz in place of the served menu of step 178, whose rule belonged to the added forgetting Y does not have). DIR: arm Q specs of sched179.py --cells cells_all.npz. Head and rows then as mk187.py makes Y from Q. Compared field by field with Y on file: only name, arm, cells and the tables differ"""
import json,sys,os
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';WS=(6,4,3,2)
for c in 'abc':
    for i in (0,1):
        d=json.load(open(f'{sys.argv[1]}/q179{c}50Q{i}.json'));y=json.load(open(SP+f'q179{c}50Y{i}.json'));assert d['cells']=='cells_all.npz' and d['drop']==[]
        d.update(driver='joint187',cmp='U8z',mid=[[f'V178w{w}',f'U{w}z'] for w in WS],mf=y['mf']);assert {k for k in set(d)|set(y) if k!='rows' and d.get(k)!=y.get(k)}=={'cells'},[(k,d.get(k),y.get(k)) for k in set(d)|set(y) if k!='rows' and d.get(k)!=y.get(k)]
        a,b=f'_79{c}50Q',f'_79{c}50X';n=0;last=0
        for r,o in zip(d['rows'],y['rows']):
            m=r['meta'];assert r['rid'].count(a)==1;r['rid']=r['rid'].replace(a,b);m['arm']=m['arm'][:-1]+'X';m['res']='NONE'
            assert r['rid']==o['rid'].replace(f'_79{c}50Y',b) and {k for k in r if r[k]!=o[k]}=={'rid','meta'} and {k for k in set(m)|set(o['meta']) if m.get(k)!=o['meta'].get(k)}=={'arm','tab'},{k for k in set(m)|set(o['meta']) if m.get(k)!=o['meta'].get(k)}
        f=SP+f'q179{c}50X{i}.json';x=json.dumps(d);assert not os.path.exists(f) or open(f).read()==x;open(f,'w').write(x);print(os.path.basename(f),len(d['rows']),'slots',d['mf'])
