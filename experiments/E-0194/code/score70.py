"""score70.py: step 70, frozen reading: arm RS (random sign of the codec's residual, layers 8-15) against F1u (real sign) and K1 (none), closed by 4,096, 546 puzzles. Host"""
import json,glob,re,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;R={}
for n,p in(('F1u','E-0194/b/F1u_0[0-7]'),('K1','E-0191/out/f/t68_K1_[0-3]'),('RS','E-0191/out/f/t70t_randb1_1_t68_K1_[0-3]')):
    R[n]={r['group']:(100.*(TE in r['gen'][:4096]),r['seed'],len(r['meta']['gold']['rows']),r['gen'][:4096]) for f in sorted(glob.glob(A+p+'.jsonl')) for r in map(json.loads,open(f)) if r['meta']['task']=='zebra'}
I=sorted(R['K1']);assert len(I)==546 and set(I)==set(R['RS'])<=set(R['F1u']) and all(len({R[n][k][1] for n in R})==1 for k in I),{n:len(v) for n,v in R.items()}
X={n:np.array([R[n][k][0] for k in I]) for n in R};h=np.array([R['K1'][k][2] for k in I]);j=np.random.default_rng(0).integers(0,546,(10000,546));m=lambda n:X[n][j].mean(1);ci=lambda v:'[%.1f, %.1f]'%tuple(np.percentile(v,(2.5,97.5)))
a=(X['RS']-X['F1u']).mean();sh=(X['K1']-X['RS']).mean()/(X['K1']-X['F1u']).mean();lo,hi=np.percentile(m('RS')-m('F1u'),(2.5,97.5));print({n:round(X[n].mean(),1) for n in X},'RS-F1u %+.1f'%a,ci(m('RS')-m('F1u')),'K1-RS %+.1f'%(X['K1']-X['RS']).mean(),ci(m('K1')-m('RS')),'kept share %.2f'%sh,ci((m('K1')-m('RS'))/(m('K1')-m('F1u'))))
print('5-6 houses',{n:round(X[n][h>=5].mean(),1) for n in X});w={n:1000*sum(R[n][k][3].count(13462) for k in I)/sum(len(R[n][k][3]) for k in I) for n in R}
print('FROZEN:','SIZE' if sh>=.5 and (lo<=0<=hi or a<7.3) else 'SIGN' if sh<.5 and lo>0 else 'OPEN')
