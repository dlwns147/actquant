"""mk195.py (host): constants U{4,3,2}k_cmp.npz = U{w}z + x of k195.npz; specs q179{a,b,c}50K{0,1}: tables of sched179.py (arm Q's rule, cells_all) on the prices of price195.py; rows else as arm X. Smoke s179h = s179y with these constants (its tables kept)"""
import json,os,sys,argparse,tempfile,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';SP,CO=A+'specs/',A+'out/coef/';import sched179 as S,joint195
Z=np.load(HERE+'/../k195.npz');x=Z['x'].reshape(24,32);p0=S.prices
def prices(d,t): st,kv=p0(d,t);st=st*Z['ratio'];return np.maximum.accumulate(st[:,::-1],1)[:,::-1],kv
def put(f,d):
    t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,f+' is on file with other content';open(f,'w').write(t)
for w in(4,3,2):
    u=np.load(CO+f'U{w}z_cmp.npz');d={k:u[k] for k in u.files};d['x']=x;f=CO+f'U{w}k_cmp.npz'
    if os.path.exists(f): z=np.load(f);assert all(np.array_equal(z[k],d[k]) for k in d)
    else: np.savez(f,**d)
d=json.load(open(SP+'s179y.json'));d.update(driver='joint195',mid=joint195.MID)
for r in d['rows']: assert r['rid'].count('_79y')==1;r['rid']=r['rid'].replace('_79y','_79h');r['meta']['arm']=r['meta']['arm'][:-1]+'h'
put(SP+'s179h.json',d);S.prices=prices;tmp=tempfile.mkdtemp()
for k,c in(('N4','a'),('N8','b'),('N16','c')):
    S.K9.SP=tmp;S.specs(argparse.Namespace(out=tmp,k=[k],r=[.5],arms=['Q'],kv=S.O+'p179h_k1',cells=HERE+'/cells_all.npz',drop=(),floor=0,kvsign=1))
    for i in(0,1):
        q=json.load(open(f'{tmp}/q179{c}50Q{i}.json'));y=json.load(open(SP+f'q179{c}50X{i}.json'));n=0
        for a,b in zip(q['rows'],y['rows']):
            assert a['rid'].replace(f'{c}50Q',f'{c}50X')==b['rid'] and a['meta']['M']==b['meta']['M'];n+=a['meta']['tab']!=b['meta']['tab'];b['meta']['tab']=a['meta']['tab'];b['rid']=b['rid'].replace(f'{c}50X',f'{c}50K');b['meta']['arm']=b['meta']['arm'][:-1]+'K'
        y.update(driver='joint195',mid=joint195.MID);put(SP+f'q179{c}50K{i}.json',y);print(f'q179{c}50K{i}',len(y['rows']),'rows; tables unlike arm X:',n)
