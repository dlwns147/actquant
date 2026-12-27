"""mk193.py [SPECDIR] (host): specs of step 193: arm E from arm C's, arm W from arm Y's: q179{a,b,c}50{E,W}{0,1}, smokes s179e (from s179c), s179v (from s179y). Head: driver, + kappa 2; rows: name, arm, + meta.kappa 2; every other field (items, prompts, seeds, caps, tables, order, constants) is compared and equal. A file on record with other content is not replaced"""
import json,os,sys
S=sys.argv[1] if len(sys.argv)>1 else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for p,b,o,n in(('C','E','joint190','joint193e'),('Y','W','joint187','joint193w')):
    for t in [f'q179{c}50{{}}{i}' for c in 'abc' for i in(0,1)]+['s179{}']:
        q=t[0]=='q';u,v=(p,b) if q else (p.lower(),dict(E='e',W='v')[b]);O=json.load(open(S+t.format(u)+'.json'));d=json.loads(json.dumps(O));assert (d['driver'],d['cmp'],d['kvsign'])==(o,'U8z',1) and 'kappa' not in d,t
        d.update(driver=n,kappa=2);x,y=('_79'+t[4:7]+u,'_79'+t[4:7]+v) if q else ('_79'+u,'_79'+v)
        for r,r0 in zip(d['rows'],O['rows']):
            m=r['meta'];assert r['rid'].count(x)==1 and m['arm'][-1]==u and (m['res'],m['gate'])==('NONE',1),(r['rid'],m['arm']);r['rid']=r['rid'].replace(x,y);m['arm']=m['arm'][:-1]+v;m['kappa']=2
            assert {k for k in r if r[k]!=r0[k]}=={'rid','meta'} and set(r)==set(r0) and {k for k in m if m[k]!=r0['meta'].get(k)}=={'arm','kappa'} and set(m)==set(r0['meta'])|{'kappa'}
        assert {k for k in d if d[k]!=O.get(k)}=={'driver','kappa','rows'} and set(d)==set(O)|{'kappa'};f=S+t.format(v)+'.json';z=json.dumps(d)
        if os.path.exists(f) and open(f).read()!=z: sys.exit(f+' is on file with other content: not replaced')
        os.path.exists(f) or open(f,'w').write(z);print(os.path.basename(f),len(d['rows']),'rows =',t.format(u),'+ kappa 2; caps',sorted({r['meta']['M'] for r in d['rows']})[:2])
