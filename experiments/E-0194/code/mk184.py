"""mk184.py [DIR] (host): specs of step 184 from arm P's: q179{a,b,c}{60,50,70}{N,M}{0,1}, smokes s179n, s179m. Same items, prompts, seeds, caps, blocks (pmk), order, signs, slots; other: row name, arm, the state codec (meta.res, gate, head cmp / codec / driver)"""
import json,os,sys
S=sys.argv[1] if len(sys.argv)>1 else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';UB=14598240
for t in [f'q179{c}{r}{{}}{i}' for r in(60,50,70) for c in 'abc' for i in(0,1)]+['s179{}']:
    for a in 'NM':
        b,p=(a,'P') if t[0]=='q' else (a.lower(),'p');d=json.load(open(S+t.format(p)+'.json'));assert (d['driver'],d['plan'],d['cmp'],d['ledger_state'],d['real'])==('joint179p','U8','U8h',UB,UB) and (t[0]=='s' or d['kvsign']==1),t
        d.update(driver='joint184',kvsign=1,**(dict(cmp='NONE',codec='nearest') if a=='N' else dict(cmp='U8a',codec='comp')));u=t[4:7]+'{}' if t[0]=='q' else '{}'
        for r in d['rows']:
            m=r['meta'];o='_79'+u.format(p);assert r['rid'].count(o)==1 and m['j']=='PMK' and m['arm'].endswith(u.format(p)) and 'res' not in m,(r['rid'],m['arm']);r['rid']=r['rid'].replace(o,'_79'+u.format(b));m['arm']=m['arm'][:-1]+b;m.update(res='NONE' if a=='N' else 'A2F',gate=1)
        f=S+t.format(b)+'.json';x=json.dumps(d)
        if os.path.exists(f) and open(f).read()!=x: sys.exit(f+' is on file with other content: not replaced')
        open(f,'w').write(x);print(os.path.basename(f),len(d['rows']),d['cmp'],d['codec'],'slots',d['mf'],'caps',sorted({r['meta']['M'] for r in d['rows']})[::max(1,len(d['rows'])-1)][:2])
