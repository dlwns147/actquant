"""mk211.py const | take | specs (step 211, arm B; numpy; container or host)
  const   U2nz_cmp.npz = U2nu (run211l.sh) + x = 0, use = 1, plan V178w2, as mk187.py made U2z from U2u; prints the law before and after, beside arm X's at 2 bit where its law is on file. Gate: median |b| and |c| left are smaller than before
  take    host: U2nz, U2nu from E-0194/b/s211c.jsonl.* (brought back by gs14b.sh) into /data-store1's constants, needed for Slurm only
  specs   q179a50B{0,1} from q179a50X{0,1}, smoke s179b from s179y: driver joint211, constants of the 2-bit store U2nz, names; every table, cap, seed, order as in X"""
import json,os,sys,numpy as np
A=next(p for p in('/SSD/actquant_rloop/','/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.isdir(p+'E-0191/specs'));CO,SP=A+'E-0191/out/coef/',A+'E-0191/specs/';HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,HERE+'/../../E-0191/code']
def put(f,d):
    if os.path.exists(f): z=np.load(f);assert set(z.files)==set(d) and all(np.array_equal(z[k],d[k]) for k in d),f+' is on file with other content';print(f,'on file, the same');return
    np.savez(f,**d);print('written',f)
def const():
    import mkcmp as K;u,x=np.load(CO+'U2nu_cmp.npz'),np.load(CO+'U2z_cmp.npz');d={k:u[k] for k in u.files};assert str(d['plan'])=='U2n' and not d['ah'].any() and float(d['kap'])==float(x['kap'])==.5 and float(d['tau'])==float(x['tau'])==.05;d.update(plan=np.array('V178w2'),x=np.zeros((24,32)),use=np.ones((24,32),bool));assert set(d)==set(x.files);L={}
    for n in('U2','U2u','U2n','U2nu'):
        f=A+f'E-0194/law/{n}.jsonl.gain.npz'
        if os.path.exists(f): L[n]=K.fit(np.load(f)['gram'].astype(float).sum(0))[0].reshape(-1,3);print(f"law {n}: median a b c {np.median(L[n],0).round(4)}, |a| |b| |c| {np.median(abs(L[n]),0).round(4)}")
    m=lambda n:np.median(abs(L[n]),0)[1:];print('constants bh, ch, median: B',[round(float(np.median(d[k])),4) for k in('bh','ch')],' X',[round(float(np.median(x[k])),4) for k in('bh','ch')],'; heads without a correction',int(((d['bh']==0)&(d['ch']==0)).sum()));ok=bool((m('U2nu')<m('U2n')).all() and np.isfinite(d['bh']).all() and np.isfinite(d['ch']).all())
    if ok: put(CO+'U2nz_cmp.npz',d)
    print('mk211 const','PASS' if ok else 'FAIL: the correction leaves more than there was');sys.exit(not ok)
def take():
    for n in('U2nz','U2nu'): z=np.load(A+f'E-0194/b/s211c.jsonl.{n}_cmp.npz');put(CO+n+'_cmp.npz',{k:z[k] for k in z.files})
def specs():
    import joint211 as J
    for n,o,a,b in [('s179y','s179b','_79y','_79b')]+[(f'q179a50X{i}',f'q179a50B{i}','_79a50X','_79a50B') for i in(0,1)]:
        X=json.load(open(SP+n+'.json'));d=json.loads(json.dumps(X));assert X['driver']=='joint187' and X['mid']==[[f'V178w{w}',f'U{w}z'] for w in(6,4,3,2)];d.update(driver='joint211',mid=J.MID)
        for r in d['rows']: assert r['rid'].count(a)==1;r['rid']=r['rid'].replace(a,b);r['meta']['arm']=r['meta']['arm'][:-1]+b[-1]
        assert {q for q in set(d)|set(X) if d.get(q)!=X.get(q)}=={'driver','mid','rows'} and all({q for q in r if r[q]!=x[q]}=={'rid','meta'} and {q for q in r['meta'] if r['meta'][q]!=x['meta'][q]}=={'arm'} for r,x in zip(d['rows'],X['rows']));f=SP+o+'.json';t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,(f,'other content');open(f,'w').write(t)
        print(o,len(d['rows']),'rows,',d['mf'],'slots; texts that get a 2-bit head',sum(any(w==2 for _,e in r['meta']['tab'] for w,_ in e.get('m',[])) for r in d['rows']))
if __name__=='__main__': dict(const=const,take=take,specs=specs)[sys.argv[1]]()
