"""mk156.py (host: go; container CPU: check, end, grade): step 156, arms JKA (cJA, driver joint149.py) and KAr (cKr, joint153.py) UNCHANGED on F16, the 100 fresh puzzles of step 151 (limit 24,576, two seeds; rows, order, seeds, limits of bd51cJK). Headers copied from bd49bJA_00 / bd53bKr_00.
  go | check SPEC.. | end cJA|cKr | grade cJA|cKr   specs bd56c{JA,Kr}_NN, results pu_d56c{JA,Kr}_zebra. Prints no score. Formulas and checks of mk153.py (imported, not edited)"""
import sys,json,os,glob,inspect,numpy as np
import mk153 as K3
MK,Z,M,R,E,rd,kd,NAME=K3.MK,K3.MK.Z,K3.MK.M,K3.MK.R,K3.MK.E,K3.MK.rd,K3.MK.kd,K3.MK.NAME;SRC=dict(JA=('bd49bJA_00','HjK'),Kr=('bd53bKr_00','HKs'));head=lambda a:{k:v for k,v in rd(SRC[a][0]).items() if k!='rows'}
def go():
    w=lambda X:[(x['group'],x['seed'],x['prompt_ids'],x['meta']['M'],x['n_end'],x['rid'][-1]) for x in X]
    for a,(src,j) in SRC.items():
        h=head(a);m0=rd(src)['rows'][0]['meta'];N=[];cv=[];two=[]
        for f in sorted(glob.glob(R+'bd51cJK_[0-9][0-9].json')):
            n=f[-7:-5];d=json.load(open(f));assert w(rd('bd51cK_'+n)['rows'])==w(d['rows']);O=[]
            for x in d['rows']:
                assert kd(x)=='HjK' and not x['hist'] and x['sched']==[[1,['rsr']]] and x['n_end']==24576 and x['rid'][:-1]==x['group']+'_51cJK';p=len(x['prompt_ids']);F=MK.simJ(j,p,p+x['n_end'],x['meta']['M'],h['pb']);assert None not in F.values() and max(v[1] for v in F.values())<=x['meta']['M'],(x['rid'],'does not fit')
                s=MK.sx(F) if j=='HjK' else -1;cv.append(s-p if s>0 else 0);two.append(next((q-p for q,v in F.items() if v[0][2]),0));e={k:m0[k] for k in('plan','res','gate','dbl') if k in m0}
                O.append(dict(x,rid=f"{x['group']}_56c{a}{x['rid'][-1]}",meta=dict(x['meta'],label='step156',arm=f'd56c{a}',j=j,**e)))
            g=R+f'bd56c{a}_{n}.json';D=dict(h,rows=O);assert not os.path.exists(g) or json.load(open(g))==D,(g,'is on file with other content');json.dump(D,open(g,'w'));N.append(len(O))
        assert N==[25]*8;print(f'bd56c{a}_00..07 rows {N}',h,'| state converted at written token',M.rng(cv),'| first lowering to 2 bit',M.rng(two))
def old(f,a):
    s=inspect.getsource(getattr(Z,f)).replace('d44','d56').replace('mk144.py','mk156.py').replace('run144.sh','run156.sh');assert s.count('d56')>=2;ns=dict(vars(Z));ns['head']=lambda *_:head(a[1:]);exec(s,ns);return ns[f](a)
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        bad=0
        for n in v:
            NAME[0]=n[1:] if n[0]=='b' else n
            try: k=K3.check(dict(np.load(E+NAME[0]+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes, widths, conversion equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    if w=='go': go()
    else: assert w in('end','grade') and v[0] in('cJA','cKr');old(w,v[0])
