"""mk210.py const | take | specs (step 210, arm T; numpy; container or host)
  const   U3dz_cmp.npz = U3du + x = 0, use = 1, plan V178w3, as mk187.py made U3z from U3u; prints the law before and after, beside arm X's at 3 bit where its law is on file. Gate: median |b| and |c| left are smaller than before
  take    host: U3dz from E-0194/b/s210l.jsonl.U3dz_cmp.npz (brought back by gs14b.sh) into /data-store1's constants, needed for Slurm only
  specs   q179a50T{0,1} from q179a50X{0,1}, smoke s179t from s179y: driver joint210, constants of the 3-bit store U3dz, names; every table, cap, seed, order as in X"""
import json,os,sys,numpy as np
A=next(p for p in('/SSD/actquant_rloop/','/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.isdir(p+'E-0191/specs'));CO,SP=A+'E-0191/out/coef/',A+'E-0191/specs/';HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,HERE+'/../../E-0191/code']
def put(f,d):
    if os.path.exists(f): z=np.load(f);assert set(z.files)==set(d) and all(np.array_equal(z[k],d[k]) for k in d),f+' is on file with other content';print(f,'on file, the same');return
    np.savez(f,**d);print('written',f)
def const():
    import mkcmp as K;u,x=np.load(CO+'U3du_cmp.npz'),np.load(CO+'U3z_cmp.npz');d={k:u[k] for k in u.files};assert str(d['plan'])=='U3d' and not d['ah'].any() and float(d['kap'])==float(x['kap'])==.5 and float(d['tau'])==float(x['tau'])==.05;d.update(plan=np.array('V178w3'),x=np.zeros((24,32)),use=np.ones((24,32),bool));assert set(d)==set(x.files);L={}
    for n in('U3','U3u','U3d','U3du'):
        f=A+f'E-0194/law/{n}.jsonl.gain.npz'
        if os.path.exists(f): L[n]=K.fit(np.load(f)['gram'].astype(float).sum(0))[0].reshape(-1,3);print(f"law {n}: median a b c {np.median(L[n],0).round(4)}, |a| |b| |c| {np.median(abs(L[n]),0).round(4)}")
    m=lambda n:np.median(abs(L[n]),0)[1:];print('constants bh, ch, median: T',[round(float(np.median(d[k])),4) for k in('bh','ch')],' X',[round(float(np.median(x[k])),4) for k in('bh','ch')],'; heads without a correction',int(((d['bh']==0)&(d['ch']==0)).sum()));ok=bool((m('U3du')<m('U3d')).all() and np.isfinite(d['bh']).all() and np.isfinite(d['ch']).all())
    if ok: put(CO+'U3dz_cmp.npz',d)
    print('mk210 const','PASS' if ok else 'FAIL: the correction leaves more than there was');sys.exit(not ok)
def take(): z=np.load(A+'E-0194/b/s210l.jsonl.U3dz_cmp.npz');put(CO+'U3dz_cmp.npz',{k:z[k] for k in z.files})
def specs():
    import joint210 as J
    for n,o,a,b in [('s179y','s179t','_79y','_79t')]+[(f'q179a50X{i}',f'q179a50T{i}','_79a50X','_79a50T') for i in(0,1)]:
        X=json.load(open(SP+n+'.json'));d=json.loads(json.dumps(X));assert X['driver']=='joint187' and X['mid']==[[f'V178w{w}',f'U{w}z'] for w in(6,4,3,2)];d.update(driver='joint210',mid=J.MID)
        for r in d['rows']: assert r['rid'].count(a)==1;r['rid']=r['rid'].replace(a,b);r['meta']['arm']=r['meta']['arm'][:-1]+b[-1]
        assert {q for q in set(d)|set(X) if d.get(q)!=X.get(q)}=={'driver','mid','rows'} and all({q for q in r if r[q]!=x[q]}=={'rid','meta'} and {q for q in r['meta'] if r['meta'][q]!=x['meta'][q]}=={'arm'} for r,x in zip(d['rows'],X['rows']));f=SP+o+'.json';t=json.dumps(d);assert not os.path.exists(f) or open(f).read()==t,(f,'other content');open(f,'w').write(t)
        print(o,len(d['rows']),'rows,',d['mf'],'slots; texts that get a 3-bit head',sum(any(w==3 for _,e in r['meta']['tab'] for w,_ in e.get('m',[])) for r in d['rows']))
if __name__=='__main__': dict(const=const,take=take,specs=specs)[sys.argv[1]]()
