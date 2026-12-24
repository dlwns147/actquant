"""mk194s.py (dry|go): step 59. Which of the 45 heads of layers 16-23 where HX1017 and DB7 differ hold 'the solution follows'? Same rows as step 58 (ansR_DB.json). GU = DB (DB7, DB7_u2) with HX1017's width and constants in the heads HX1017 holds WIDER; GD = in those it holds NARROWER; RU, RD = the reverse (HC with DB7's in them). A2 = answer map without HX1017: least loss of old content (mk51.py) with layer 0's damage <= the least-damage map's, total <= 1.5 x least, 7 MB, compensated with the uniform-map constants. GU, GD, RU, RD have unequal bytes: diagnosis only. Container"""
import sys,json
R0='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';s=open(R0+'mk51.py').read();a_=sys.argv;sys.argv=['x','dry'];exec(s[s.index('import numpy'):]);sys.argv=a_
B=R+'E-0194/';C2=R+'work/rloop/experiments/E-0191/calls/coef/';ld=lambda f:torch.load(R+f,weights_only=False,map_location='cpu');PL=dict(DB=ld('E-0189/plans/DB7.pt'),HC=ld('E-0183/plans/HX1017.pt'));Z=dict(DB=dict(np.load(C2+'DB7_u2_cmp.npz')),HC=dict(np.load(C2+'HX1017_u2_cmp.npz')));WX,WD=P['HX1017'],P['DB7'];T={'U':(lay>=16)&(WX>WD),'D':(lay>=16)&(WX<WD)};print('heads',{k:int(v.sum()) for k,v in T.items()});A={}
def put(w,z,n):
    p=copy.deepcopy(PL['HC']);[p['plan'][k][0].copy_(torch.as_tensor(w[32*l:32*l+32]).to(p['plan'][k][0].dtype)) for l,k in enumerate(sorted(p['plan']))];A[n]=w;print(n,'bytes',by(w),'mean bits 16-23 %.2f'%w[lay>=16].mean())
    if sys.argv[1]=='go': torch.save(p,B+n+'.pt');np.savez(C+n+'_cmp.npz',**{**z,'plan':np.array(n)})
for b,o,nm in(('DB','HC','G'),('HC','DB','R')):
    for x,m in T.items():
        w=(WD if b=='DB' else WX).copy();w[m]=(WX if b=='DB' else WD)[m];z={k:v.copy() for k,v in Z[b].items()}
        for k in('ah','bh','ch'): z[k].reshape(-1)[m]=Z[o][k].reshape(-1)[m]
        put(w,z,nm+x)
D0=dm*(lay==0)[:,None];g=solve(dm);d00=at(D0,g)
def sol2():
    K=[LinearConstraint(M,1,1),LinearConstraint(csr_matrix(by_[None]),0,CAP-b0),LinearConstraint(csr_matrix(dm.reshape(1,-1)),0,1.5*d0),LinearConstraint(csr_matrix(D0.reshape(1,-1)),0,d00*1.001)];r=milp(L.ravel(),constraints=K,integrality=np.ones(N),bounds=Bounds(0,1),options=dict(time_limit=60,mip_rel_gap=1e-4));assert r.x is not None;return r.x.reshape(768,5).argmax(1)
w=bw[sol2()];U={q:np.load(C+f'U{q}u_cmp.npz') for q in BW};q_=w.reshape(24,32);put(w,dict(**{x:sum(np.where(q_==q,U[q][x],0) for q in BW).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05),'A2')
print('kap tau of DB',Z['DB']['kap'],Z['DB']['tau'])
for n,w in(('A2',A['A2']),('HX',WX),('DB7',WD)):
    j=np.searchsorted(bw,w);l=L[np.arange(768),j]*(mem>40);print(n,'damage %.2f layer 0 %.3f loss slow'%(at(dm,j),at(D0,j)),{f'{x}-{y-1}':round(float(l[(lay>=x)&(lay<y)].sum()),1) for x,y in((0,1),(1,11),(11,16),(16,24))},'heads (18,8) (22,13):',w[18*32+8],w[22*32+13],'wider group at 2 bits',int((w[T['U']]==2).sum()))
if sys.argv[1]=='go':
    S=json.load(open(R+'E-0191/specs/ansR_DB.json'))
    for n in A: S['plan']=n;json.dump(S,open(R+f'E-0191/specs/ansR_{n}.json','w'))
