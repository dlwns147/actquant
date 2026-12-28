"""mk199.py (host): constants U{8,6,4,3,2}o_cmp.npz = U{w}z with b = c = 0; specs q179{a,b,c}50O{0,1} = arm X's field by field but driver, constants, names; smoke s179o from s179y"""
import json,os,numpy as np,joint199
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';SP,CO=A+'specs/',A+'out/coef/'
def put(f,d):
    t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,f;open(f,'w').write(t);print(os.path.basename(f),len(d['rows']))
for w in(8,6,4,3,2):
    u=np.load(CO+f'U{w}z_cmp.npz');d={k:u[k] for k in u.files};d['bh']=0*d['bh'];d['ch']=0*d['ch'];f=CO+f'U{w}o_cmp.npz'
    if not os.path.exists(f): np.savez(f,**d)
for n,o,a,b,l in [('s179y','s179o','_79y','_79o','o')]+[(f'q179{c}50X{i}',f'q179{c}50O{i}',f'_79{c}50X',f'_79{c}50O','O') for c in 'abc' for i in(0,1)]:
    d=json.load(open(SP+n+'.json'));d.update(driver='joint199',cmp='U8o',mid=joint199.MID)
    for r in d['rows']: assert r['rid'].count(a)==1;r['rid']=r['rid'].replace(a,b);r['meta']['arm']=r['meta']['arm'][:-1]+l
    put(SP+o+'.json',d)
