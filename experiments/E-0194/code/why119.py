"""why119.py (host), after partner p57, p58 (post hoc, frozen reading of step 116 kept apart): SQr = squared per-write price on sure answer tokens with RANDOM signs (mean of r1, r2), no cross terms between tokens. Same ranking rule; price per byte of the 55 against the 57; the 7 MB plan each price builds (dp110) and how many of the 55 it keeps at HX1017's width or more; split halves of texts"""
import io,contextlib,os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H)
with contextlib.redirect_stdout(io.StringIO()): exec(open(H+'/read116.py').read())
import dp110 as DP
z=np.load(A+'E-0194/q117.npz');q,c=z['q55'].ravel(),z['q57'].ravel();LI={w:load(w,'st_I') for w in('r1','r2')}
f=lambda d:np.stack([d[r].sum(-1) for r in R]);C={'SQ (ones)':f(I),'SQr':(f(LI['r1'])+f(LI['r2']))/2,'ADD':np.mean([np.stack([S[w][r][...,0]**2 for r in R]) for w in('r1','r2')],0)}
i7,hx=IX['I7'],IX['HX1017'];by=DP.HB;db=lambda m:(by[hx[m]]-by[i7[m]]).sum()
def show(n,x):      # x [768, 5]
    v=[x[a,IX[p]].sum() for p in PL];g=lambda m:(x[m,i7[m]]-x[m,hx[m]]).sum()/db(m);o=DP.dp(x,6997856);last={PL[i] for i in np.argsort(v)[-2:]}
    print(f'{n:22s} Spearman {spearmanr(v,me)[0]:.2f} last two {sorted(last)} | per byte 55 / 57 = {g(q)/g(c):.2f} | its 7 MB plan: of the 55 at HX width or more {(o[q]>=hx[q]).sum()}, at I7 width or less {(o[q]<=i7[q]).sum()}; of the 57 {(o[c]>=hx[c]).sum()}; widths {np.bincount(o,minlength=5).tolist()}');return o
P={}
for n,x in C.items(): P[n]=show(n,x.mean(0))
for n in('SQ (ones)','SQr'):
    for h in(0,1): show(n+f' half {h}',C[n][h::2].mean(0))
e=np.load(A+'E-0128/p52/calib152.npz');col={int(w):i for i,w in enumerate(e['widths'])};show('Eq8 old run',e['cost'][:,[col[w] for w in(2,3,4,6,8)]].astype(float))
for k in'GI': show('p103 '+k,np.nanmean(np.stack([np.concatenate([y['st_'+k] for y in x]) for x in B]).sum(-1),(0,1,2)).reshape(768,5))
u=(P['SQr']!=P['SQ (ones)']).sum();print('heads that differ SQr / SQ',u)
