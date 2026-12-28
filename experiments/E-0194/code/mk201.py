"""mk201.py (host): step 201, specs q179{a,b,c}60O{0,1} = arm X's at .60 field by field but driver, constants, names (mk199.py's rule)"""
import json,os,sys,joint199
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for c in 'abc':
    for i in (0,1):
        d=json.load(open(S+f'q179{c}60X{i}.json'));r0=json.load(open(S+f'q179{c}50O{i}.json'));d.update(driver='joint199',cmp='U8o',mid=joint199.MID)
        a,b=f'_79{c}60X',f'_79{c}60O'
        for r in d['rows']: assert r['rid'].count(a)==1;r['rid']=r['rid'].replace(a,b);r['meta']['arm']=r['meta']['arm'][:-1]+'O'
        diff={k for k in d if k!='rows' and d.get(k)!=r0.get(k)};print(c,i,len(d['rows']),'differs from the .50 O spec in',diff)
        f=S+f'q179{c}60O{i}.json';assert not os.path.exists(f);json.dump(d,open(f,'w'))
