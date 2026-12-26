"""read143.py [part]: step 143, frozen reading (plan.md): PASSES if Spearman(KL to the original, accuracy) exceeds Spearman(KL to W4 exact, accuracy) by .2 or more AND the noise-free law of HX1017 is closer to the original than the W4 exact state (paired interval off 0). Else the reference is not the cause.
Order = - Spearman(KL, natural right by 8,192), so that 1 = the lowest KL has the best accuracy. KL = token mean over 32 texts, positions from the first generated token to 4,096. Intervals: 10,000 draws over texts, the same draws for all plans, accuracy fixed. The verdict is on the points for Spearman, as frozen; interval, leave-one-plan-out range and the
settings apart are told beside. Files: E-0194/b/k143_*.jsonl.kl143.npz (R143_DIR: another folder). 'part' = print what is there, no verdict"""
import os,sys,numpy as np
from scipy.stats import rankdata
from plans143 import P
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b'));B=os.environ.get('R143_DIR',A+'E-0194/b');part=sys.argv[1:]==['part'];Z={};N=list(P)
for k in N[1:]:
    f=f'{B}/k143_{k}.jsonl.kl143.npz'
    if not os.path.exists(f): assert part,('missing',f);print('missing',k);continue
    z=np.load(f);v=P[k];assert str(z['plan'])==v['plan'] and str(z['cmp'])==v['cmp'] and str(z['lin'])==str(v['lin']) and str(z['weights'])=='w4' and z['arms'].tolist()==['E','L' if v['lin'] else 'P'],k;Z[k]=z
z0=next(iter(Z.values()));G=z0['groups'].tolist();n=len(G);pl=z0['plen'];assert all(z['groups'].tolist()==G and (z['sha']==z0['sha']).all() for z in Z.values()) and (n==32 or part),n;K=[k for k in N if k=='exact' or k in Z]
ref='HX' if 'HX' in Z else next(iter(Z));X={r:{k:np.asarray(Z[k][r][:,1],float) for k in Z} for r in('kl_O','kl_e','kl_ek')};X['kl_O']['exact']=np.asarray(Z[ref]['kl_O'][:,0],float);X['kl_e']['exact']=np.asarray(Z[ref]['kl_e'][:,0],float)
q=max(float(np.nanmax(np.abs(z['kl_O'][:,0]-Z[ref]['kl_O'][:,0]))) for z in Z.values());q1=max(abs(1000*float(np.nanmean(z['kl_O'][:,0])-np.nanmean(Z[ref]['kl_O'][:,0]))) for z in Z.values());print(f'texts {n}, tokens {int(np.isfinite(X["kl_O"]["exact"]).sum())}; W4 exact rows of the {len(Z)} runs: largest difference of a token {q:.1e}, of the mean x 1,000 {q1:.1e}')
print('256 + rest keeps of the full KL to W4 exact:',{k:round(float(np.nansum(X['kl_ek'][k])/np.nansum(X['kl_e'][k])),4) for k in Z},'(KL to the original is such a lower bound)')
cnt=np.isfinite(X['kl_O']['exact']).sum(1).astype(float);S={r:np.stack([np.nansum(X[r][k],1) for k in K]) for r in('kl_O','kl_e')};ix=np.random.default_rng(143).multinomial(n,np.full(n,1/n),10000);mean=lambda s,w:1000*(s@w.T)/(cnt@w.T);one=np.ones((1,n));pt={r:mean(S[r],one)[:,0] for r in S};bo={r:mean(S[r],ix) for r in S};ci=lambda x:np.percentile(x,(2.5,97.5));acc=np.array([P[k]['acc'] for k in K])
print(f'\n{"plan":6s} {"constants":12s} acc  KV of that run      KL x 1,000 to ORIGINAL      to W4 exact             original, plan - W4 exact   texts below')
e=K.index('exact')
for i in np.argsort(-acc):
    k=K[i];d=bo['kl_O'][i]-bo['kl_O'][e];t=(S['kl_O'][i]<S['kl_O'][e]).sum();print(f'{k:6s} {P[k]["cmp"] if k!="exact" else "-":12s} {acc[i]:.1f} {P[k]["kv"]:18s} '+' '.join(f'{pt[r][i]:8.2f} [{ci(bo[r][i])[0]:.2f}, {ci(bo[r][i])[1]:.2f}]' for r in('kl_O','kl_e'))+(f'   {pt["kl_O"][i]-pt["kl_O"][e]:+.2f} [{ci(d)[0]:+.2f}, {ci(d)[1]:+.2f}]   {t} of {n}' if k!='exact' else ''))
def order(x,a):
    """- Spearman of the columns of x [plans, draws] with a"""
    r=rankdata(x,axis=0);r=r-r.mean(0);b=rankdata(a);b=b-b.mean();return -(b@r)/np.sqrt((b@b)*(r*r).sum(0)).clip(1e-12)
def told(s,I):
    I=np.array(I);p,b={r:float(order(pt[r][I][:,None],acc[I])[0]) for r in pt},{r:order(bo[r][I],acc[I]) for r in bo};d=p['kl_O']-p['kl_e'];db=b['kl_O']-b['kl_e'];print(f'{s} ({len(I)} plans): order by KL to the original {p["kl_O"]:+.2f} [{ci(b["kl_O"])[0]:+.2f}, {ci(b["kl_O"])[1]:+.2f}], to W4 exact {p["kl_e"]:+.2f} [{ci(b["kl_e"])[0]:+.2f}, {ci(b["kl_e"])[1]:+.2f}]; difference {d:+.2f} [{ci(db)[0]:+.2f}, {ci(db)[1]:+.2f}]');return p,d
print();al=list(range(len(K)));p,d=told('ALL',al);lo={K[j]:told_ for j in al for told_ in [tuple(float(order(pt[r][[i for i in al if i!=j]][:,None],acc[[i for i in al if i!=j]])[0]) for r in('kl_O','kl_e'))]} if len(K)>3 else {}
if lo:
    f=lambda g:(min(map(g,lo.values())),max(map(g,lo.values())));print('leave one plan out: original [%+.2f, %+.2f], W4 exact [%+.2f, %+.2f], difference [%+.2f, %+.2f]'%(*f(lambda v:v[0]),*f(lambda v:v[1]),*f(lambda v:v[0]-v[1])),'| difference without',{k:round(v[0]-v[1],2) for k,v in lo.items()})
print('beside, one KV setting at a time (accuracies of two settings are mixed above):')
for s in('3 bit','lowered when full'):
    I=[i for i,k in enumerate(K) if P[k]['kv']==s]
    if len(I)>2: told('  KV '+s,I)
print('beside, by position (tokens read, prompt in): KL x 1,000 to the original / to W4 exact')
for u,w in((0,1024),(1024,2048),(2048,4096)): print(f'  {u}-{w}: '+'  '.join(f'{k} {1000*np.nanmean(X["kl_O"][k][:,u:w]):.2f} / {1000*np.nanmean(X["kl_e"][k][:,u:w]):.2f}' for k in K))
if 'HX' in Z and 'I7' in Z: print(f'I7 / HX, KL to W4 exact: {pt["kl_e"][K.index("I7")]/pt["kl_e"][K.index("HX")]:.2f} (.40 on record, step 110: other texts, KV 3 bit, constants P103)')
if set(K)==set(N) and not part:
    i=K.index('law');z=Z['law']['kl_O'].astype(float);s=np.nansum(z,2);b=1000*((s[:,1]-s[:,0])@ix.T)/(cnt@ix.T);c=ci(b);pd=1000*(s[:,1]-s[:,0]).sum()/cnt.sum();two=pd<0 and c[1]<0;print(f'\nLAW - W4 exact, KL x 1,000 to the original, rows of one batch: {pd:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]');one_=d>=.2-1e-9
    print(f'FROZEN: {"PASSES" if one_ and two else "FAILS"}: (1) order by the original better by {d:+.2f}, needs +.20: {"yes" if one_ else "no"}; (2) the noise-free law closer to the original than the W4 exact state: {"yes" if two else "no"}. '+('It earns a held-out forecast, not a claim' if one_ and two else 'The reference is not the cause; no score is built on it'))
else: print('\nNOT COMPLETE, no verdict')
