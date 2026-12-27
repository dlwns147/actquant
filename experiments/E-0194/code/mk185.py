"""mk185.py const | specs | walk [SPEC ..] | law (host; python3, numpy; walk takes minutes: container): step 185, arm Z = arm R of step 179 with the original's own write law and nothing added
  const   U8z_cmp.npz (E-0191/out/coef) = U8u_cmp.npz, every array and kap, tau as measured, + ph = 1 (the driver asks for a prompt scale; U8u was measured without one). No new fit
  specs   q179{a,b,c}{60,50}Z{0,1} from R's, smoke s179z from s179j. Different from R's row: name, arm, meta.res NONE; head: driver joint185, cmp U8z. Everything else is compared field by field
  walk    bytes and widths by mk179.walk at every token a row can reach, Z against R
  law     measured law (a, b, c) of one write, from the Gram files on disk: mean over 768 heads of |.|, and what the numbers stand on"""
import json,os,sys,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,os.path.join(HERE,'..','..','E-0191','code')]
A=os.environ.get('MK185_ROOT','/data-store1/leesangjun/SSD/SJ/actquant_rloop/');CO,SP=A+'E-0191/out/coef/',A+'E-0191/specs/'
def const():
    u=np.load(CO+'U8u_cmp.npz');d={k:u[k] for k in u.files};assert str(d['plan'])=='U8' and not d['ah'].any() and 'ph' not in d;d['ph']=np.ones((24,32));f=CO+'U8z_cmp.npz'
    if os.path.exists(f): z=np.load(f);assert set(z.files)==set(d) and all(np.array_equal(z[k],d[k]) for k in d),f+' is on file with other content';print('on file, the same');return
    np.savez(f,**d);print('written',f,'= U8u + ph 1; kap',float(d['kap']),'tau',float(d['tau']),'; heads with b, c constants',int(((d['bh']!=0)|(d['ch']!=0)).sum()),'largest bh %.3f ch %.3f'%(d['bh'].max(),d['ch'].max()))
def specs():
    for t in [f'q179{c}{r}{{}}{i}' for r in(60,50) for c in 'abc' for i in(0,1)]+['s179{}']:
        a,b=('R','Z') if t[0]=='q' else ('j','z');u=t[4:7]+'{}' if t[0]=='q' else '{}';d=json.load(open(SP+t.format(a)+'.json'));O=json.load(open(SP+t.format(a)+'.json'));assert (d['driver'],d['plan'],d['cmp'],d['plan2'],d['cmp2'])==('joint179','U8','U8a','A2','A2') and (t[0]=='s' or d['kvsign']==1),t
        d.update(driver='joint185',cmp='U8z',kvsign=1);n=0
        for r,o in zip(d['rows'],O['rows']):
            m=r['meta'];k='_79'+u.format(a);assert r['rid'].count(k)==1 and m['j']=='Tab' and m['arm'].endswith(u.format(a)) and (m['res'],m['gate'])==('A2F',1);r['rid']=r['rid'].replace(k,'_79'+u.format(b));m['arm']=m['arm'][:-1]+b;m['res']='NONE'
            assert {q for q in r if r[q]!=o[q]}=={'rid','meta'} and {q for q in m if m[q]!=o['meta'][q]}=={'arm','res'} and set(m)==set(o['meta']);n+=1
        f=SP+t.format(b)+'.json';x=json.dumps(d)
        if os.path.exists(f) and open(f).read()!=x: sys.exit(f+' is on file with other content: not replaced')
        open(f,'w').write(x);print(os.path.basename(f),n,'rows, slots',d['mf'],'; every field but name, arm, res = arm R')
def walk(*N):
    import mk179 as K
    for n in N or ['s179z']+[f'q179{c}{r}Z{i}' for r in(60,50) for c in 'abc' for i in(0,1)]:
        a,b=(json.load(open(SP+q+'.json'))['rows'] for q in(n,n.replace('Z','R').replace('s179z','s179j')));k=0;assert len(a)==len(b)
        for x,y in zip(a,b): e=len(x['prompt_ids'])+x['n_end'];v=K.walk(x,e);assert v==K.walk(y,e),x['rid'];k+=len(v)
        print('[mk185]',n,': bytes and widths by the formula = arm R at all',k,'row-tokens PASS',flush=True)
def law():
    import mkcmp;F=lambda G:mkcmp.fit(G.sum(0))[0];W=np.array(json.load(open(HERE+'/wid161.json'))['A2']).reshape(24,32);x=np.load(CO+'RES78.npz')['A2F']<0;B=A+'E-0194/'
    for n,f in(('8 bit, U8u = U8z, fit texts','law/U8u'),('8 bit, U8u = U8z, UNUSED texts','b/s142lu'),('8 bit, no constants, fit texts','law/U8'),('8 bit, U8a without the loss','b/s149lm'),('8 bit, U8a + loss A2F = R thinking','b/s149lg'),('A2 without the loss = Z, UNUSED texts','b/s149ln'),('A2 + loss A2F = R thinking','b/s149lf')):
        G=np.load(B+f+'.jsonl.gain.npz')['gram'].astype(float);l=F(G);P=np.einsum('...ii->...i',G.sum(0))[...,:3];J=np.stack([F(np.delete(G,t,0)) for t in range(len(G))]);k=len(G);se=np.sqrt((k-1)/k*((J-J.mean(0))**2).sum(0));r=lambda v:np.round(v,4).tolist()
        print(f"{n:38} {k} texts | mean |a b c| {r(abs(l).mean((0,1)))} median {r(np.median(abs(l),(0,1)))} | sum of a {l[...,0].sum():.2f} | heads off by > .05 {(abs(l)>.05).sum((0,1)).tolist()} | error of the measurement, mean {r(se.mean((0,1)))} | rms weighted by energy {r(np.sqrt((l*l*P).sum((0,1))/P.sum((0,1))))}")
        if n[0]=='8': i=np.argsort(-abs(l).max(-1).ravel())[:3];print('       largest (layer, head): a b c | old content energy',[(tuple(map(int,divmod(int(q),32))),r(l.reshape(-1,3)[q]),float('%.1e'%P.reshape(-1,3)[q,0])) for q in i],'| in the 187 heads of A2F, mean a %.4f, elsewhere %.4f'%(l[x][:,0].mean(),l[~x][:,0].mean()))
        else: print('       by last width: heads, mean signed a b c, mean |a b c|',{w:(int((W==w).sum()),r(l[W==w].mean(0)),r(abs(l[W==w]).mean(0))) for w in(2,3,4,6,8)})
if __name__=='__main__': dict(const=const,specs=specs,law=law,walk=walk)[sys.argv[1]](*sys.argv[2:])
