"""mk187.py const | specs | walk [SPEC ..] (host or container; python3, numpy): step 187, arm Y = arm Q of step 179 with the original's own write law at every width and nothing added
  const   U6z U4z U3z U2z _cmp.npz (E-0191/out/coef) = U6u U4u U3u U2u: a, b, c constants, kap, tau as measured; + x = 0, use = 1 (state179.py asks for both), plan = V178w{w}, the name of the store (same widths and row weights as U{w}). No new fit. U8z is step 185's
  specs   q179{a,b,c}{60,50,70}Y{0,1} from Q's, smoke s179y from s179w. Different from Q's row: name, arm, meta.res NONE; head: driver joint187, cmp U8z, constants in mid. Everything else is compared field by field
  walk    bytes and widths by verify179.walk at every token a row can reach, Y against Q"""
import json,os,sys,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,os.path.join(HERE,'..','..','E-0191','code')]
A=os.environ.get('MK187_ROOT','/data-store1/leesangjun/SSD/SJ/actquant_rloop/');CO,SP=A+'E-0191/out/coef/',A+'E-0191/specs/';WS=(6,4,3,2)
NM=[(f'q179{c}{r}{{}}{i}','Q','Y') for r in(60,50,70) for c in 'abc' for i in(0,1)]+[('s179{}','w','y')]
def const():
    for w in WS:
        u=np.load(CO+f'U{w}u_cmp.npz');d={k:u[k] for k in u.files};assert str(d['plan'])==f'U{w}' and not d['ah'].any() and not {'x','use'}&set(d);d.update(plan=np.array(f'V178w{w}'),x=np.zeros((24,32)),use=np.ones((24,32),bool));f=CO+f'U{w}z_cmp.npz'
        if os.path.exists(f): z=np.load(f);assert set(z.files)==set(d) and all(np.array_equal(z[k],d[k]) for k in d),f+' is on file with other content';print(f,'on file, the same');continue
        np.savez(f,**d);print('written',f,'= U%du + x 0; kap'%w,float(d['kap']),'tau',float(d['tau']),'; largest bh %.3f ch %.3f'%(d['bh'].max(),d['ch'].max()))
def specs():
    for t,a,b in NM:
        O=json.load(open(SP+t.format(a)+'.json'));d=json.loads(json.dumps(O));assert (d['driver'],d['plan'],d['cmp'],d['plan2'],d['cmp2'],d['kvsign'],d['drop'])==('joint179w','U8','U8a','A2','A2',1,[]) and d['mid']==[[f'V178w{w}',f'V178cw{w}'] for w in WS],t
        d.update(driver='joint187',cmp='U8z',mid=[[f'V178w{w}',f'U{w}z'] for w in WS]);assert {k for k in O if d[k]!=O[k]}=={'driver','cmp','mid'} and set(d)==set(O);n=0;k='_79'+(t[4:7]+a if a=='Q' else a);k2=k[:-1]+b
        for r,o in zip(d['rows'],O['rows']):
            m=r['meta'];assert r['rid'].count(k)==1 and m['j']=='Tab' and m['arm'].endswith(k[3:]) and (m['res'],m['gate'])==('A2F',1);r['rid']=r['rid'].replace(k,k2);m['arm']=m['arm'][:-1]+b;m['res']='NONE'
            assert {q for q in r if r[q]!=o[q]}=={'rid','meta'} and {q for q in m if m[q]!=o['meta'][q]}=={'arm','res'} and set(m)==set(o['meta']) and set(r)==set(o);n+=1
        f=SP+t.format(b)+'.json';x=json.dumps(d)
        if os.path.exists(f) and open(f).read()!=x: sys.exit(f+' is on file with other content: not replaced')
        open(f,'w').write(x);print(os.path.basename(f),n,'rows, slots',d['mf'],'; every field but name, arm, res = arm Q')
def walk(*N):
    import verify179 as Z
    for t,a,b in NM:
        n=t.format(b)
        if N and n not in N: continue
        P,Q=(json.load(open(SP+t.format(q)+'.json'))['rows'] for q in(b,a));k=0;c={};assert len(P)==len(Q)
        for x,y in zip(P,Q):
            p=len(x['prompt_ids']);g=lambda v:Z.walk(v['meta']['tab'],p,p+v['n_end'],v['meta']['M'],False);h=json.dumps([p,x['n_end'],x['meta']['M'],x['meta']['tab']])
            if h not in c: v=g(x);assert v==g(y),x['rid'];c[h]=len(v)
            assert h==json.dumps([len(y['prompt_ids']),y['n_end'],y['meta']['M'],y['meta']['tab']]),x['rid'];k+=c[h]
        print('[mk187]',n,f': bytes and widths by the formula = arm Q at all {k} row-tokens ({len(c)} different tables walked) PASS',flush=True)
if __name__=='__main__': dict(const=const,specs=specs,walk=walk)[sys.argv[1]](*sys.argv[2:])
