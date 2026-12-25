"""score76.py: step 76, frozen reading: closed by 4,096 with the logits of 'Wait' shifted. Host"""
import json,glob,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;W=(13784,13428);R={}
for n,p in(('F1u','E-0194/b/F1u_0[0-7]'),('K1','E-0191/out/f/t68_K1_[0-3]'),('HC','E-0194/b/HC_0[0-7]'),('FD','E-0191/out/f/t76_FD_[0-3]'),('KU','E-0191/out/f/t76_KU_[0-3]'),('HD','E-0191/out/f/t76_HD_[0-3]')):
    R[n]={r['group']:(TE in r['gen'][:4096],r['seed'],len(r['meta']['gold']['rows']),(lambda g:g[:g.index(TE)] if TE in g else g)(r['gen'][:4096])) for f in sorted(glob.glob(A+p+'.jsonl')) for r in map(json.loads,open(f)) if r['meta']['task']=='zebra'}
R={n:v for n,v in R.items() if len(v)==546};I=sorted(R['K1']);assert all(len({R[n][k][1] for n in R})==1 for k in I);j=np.random.default_rng(0).integers(0,546,(10000,546));X={n:np.array([100.*R[n][k][0] for k in I]) for n in R}
print({n:'%.1f closed, %.0f tokens, Wait %.2f per 1,000'%(X[n].mean(),np.mean([len(R[n][k][3]) for k in I]),1000*sum(sum(t in W for t in R[n][k][3]) for k in I)/sum(len(R[n][k][3]) for k in I)) for n in R})
def c(a,b): d=X[a]-X[b];return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
D={}
for a,b in(('K1','F1u'),('FD','F1u'),('K1','KU'),('HD','HC')):
    if a in R and b in R: D[a,b]=c(a,b);print(a,'-',b,'%+.1f [%.1f, %.1f]'%D[a,b])
if ('FD','F1u') in D and ('K1','KU') in D:
    u,v=D['FD','F1u'],D['K1','KU'];g=D['K1','F1u'][0];print('shares %.2f %.2f'%(u[0]/g,v[0]/g),'FROZEN:','MEDIATOR' if min(u[0],v[0])>=g/2 and min(u[1],v[1])>0 else 'MARKER' if max(u[0],v[0])<g/4 else 'PART')
