"""mk202.py (host): constants U{6,4,3,2}j = U{w}z with b, c of U8z; specs q179{a,b,c}{50,60}J{0,1} and smoke s179q from arm O's, field by field but driver, constants, names"""
import json,os,numpy as np,joint202
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/';SP,CO=A+'specs/',A+'out/coef/';e=np.load(CO+'U8z_cmp.npz')
for w in(6,4,3,2):
    u=np.load(CO+f'U{w}z_cmp.npz');d={k:u[k] for k in u.files};print(w,'median |b|',np.median(abs(u['bh'])),'8 bit',np.median(abs(e['bh'])));assert e['bh'].shape==u['bh'].shape;d['bh']=e['bh'];d['ch']=e['ch'];f=CO+f'U{w}j_cmp.npz';assert not os.path.exists(f);np.savez(f,**d)
for n,o,a,b in [('s179o','s179q','_79o','_79q')]+[(f'q179{c}{q}O{i}',f'q179{c}{q}J{i}',f'_79{c}{q}O',f'_79{c}{q}J') for q in(50,60) for c in 'abc' for i in(0,1)]:
    d=json.load(open(SP+n+'.json'));d.update(driver='joint202',cmp='U8z',mid=joint202.MID)
    for r in d['rows']: assert r['rid'].count(a)==1;r['rid']=r['rid'].replace(a,b);r['meta']['arm']=r['meta']['arm'][:-1]+'J'
    f=SP+o+'.json';assert not os.path.exists(f),f;json.dump(d,open(f,'w'));print(o,len(d['rows']))
