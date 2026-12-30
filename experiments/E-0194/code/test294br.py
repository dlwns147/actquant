"""test294b.py: TEST 0b of step 294 (frozen in log.md 12-30 08:29). Held plans of X and of N (step 243's learned queue) in bins of 128 tokens after the conversion -> each step's growth curve; a queue's KL rebuilt = first plan's late rate + sum over steps of (its increment at the age it has), a step spread over the blocks in which its bytes are really freed; against the real gradual KL of step 243 on the same texts"""
import sys,glob,json,numpy as np;sys.argv=[sys.argv[0],'d'];import mk243 as Y;S=Y.S;D=Y.D;TOK=(1748,2260,2772,3284,3796,4180,4436);BB=np.array([S.B[i] for i in range(5)],float);IW={w:i for i,w in enumerate(S.W)}
st={};TX={}
for f in sorted(glob.glob(D+'E-0191/out/f/m294b_x294b_*.npz')):
    z=np.load(f);nm=z['names'].tolist()
    for g,k in zip(z['groups'],z['klb']): st[str(g)]=k[0]/128
for b in range(1,9):
    for y in json.load(open(D+f'E-0191/specs/q179c50V_h285_p{b}.json'))['rows']: TX[y['group']]=y
real={}
for k in range(1,9):
    z=np.load(D+f'E-0194/b/q179c50V_s{k}.jsonl.sx.npz')
    for f in z.files:
        for a in 'XN':
            if f.endswith(f'_243{a}N4_50#1'): real[a,f.split('_')[0]]=z[f][:,2].astype(float)
z=np.load('../plans294b.npz');ub=lambda s:BB[4]*768-sum(BB[IW[int(w)]] for w in s);lev={a:[ub(z['s'][i])+4e5*(4-z['k'][i]).sum() for i in range(7*'XN'.index(a),7*'XN'.index(a)+7)] for a in 'XN'}
def free(a,p,T):
    """freed bytes (KV counted once a unit, any fixed rate: only the order in time is used) at every block"""
    E,_=Y.plan(a,.5,'N4',p);o=np.zeros(T//128+2);s=np.full(768,8);k=np.full(64,4);v=0.
    for n,q,i,w in sorted(E,key=lambda e:e[0]):
        if q=='s': v+=BB[IW[int(s[i])]]-BB[IW[int(w)]];s[i]=w
        else: v+=4e5*(k[i]-w);k[i]=w
        j=max(0,(n-p)//128+(1 if (n-p)%128 else 0))
        if j<len(o): o[j:]=v
    return o
R={};late=lambda x:x[8:].mean()
cur=np.mean([st[g] for g in st],0);print('texts',len(st));print('mean m nats a token by age (bins of 128, every second)')
for i,n in enumerate(nm): print(f'{n:8s}',*[f'{1e3*v:6.2f}' for v in cur[i,::2]])
for g,k in st.items():
    p=len(TX[g]['prompt_ids'])
    for a in 'XN':
        if (a,g) not in real: continue
        v=real[a,g];o=7*'XN'.index(a);fr=free(a,p,5120);L=lev[a];j0=int(np.argmax(fr>=L[0]));j1=min(int(np.argmax(fr>=L[6]))+1 if (fr>=L[6]).any() else len(fr),len(v)//128,j0+30);pr=np.full(j1-j0,late(k[o]));pf=np.array([np.interp(fr[j],L,range(7)) for j in range(j0,j1)]);flat=np.array([np.exp(np.interp(x,range(7),np.log([late(k[o+i]) for i in range(7)]))) for x in pf])
        for i in range(1,7):
            c=np.interp(fr[j0:j1],[L[i-1],L[i]],[0,1]);w=np.diff(np.r_[0,c]);inc=k[o+i]-k[o+i-1]
            for b in range(j1-j0):
                for q in range(b+1): pr[b]+=w[q]*inc[min(b-q,15)]
        R[a,g]=(pr*128,np.array([v[128*j:128*j+128].sum() for j in range(j0,j1)]),flat*128,pf)
j0_=lambda a,g:int(np.argmax(free(a,len(TX[g]['prompt_ids']),5120)>=lev[a][0]))
G=[g for g in st if ('X',g) in R and ('N',g) in R];rng=np.random.default_rng(0);ix=rng.integers(0,len(G),(5000,len(G)))
def ratio(u,v): u,v=np.array(u),np.array(v);b=u[ix].sum(1)/v[ix].sum(1);return f'{u.sum()/v.sum():.3f} [{np.quantile(b,.025):.3f}, {np.quantile(b,.975):.3f}]',u.sum()/v.sum()
s=lambda a,i,lo=0,hi=9:[R[a,g][i][(R[a,g][3]>=lo)&(R[a,g][3]<hi)].sum() for g in G]
for a in 'XN': print(a,'rebuilt with ages / real',ratio(s(a,0),s(a,1))[0],'| held x time / real',ratio(s(a,2),s(a,1))[0],'| last part (from the plan of 4,180) with ages',ratio(s(a,0,5),s(a,1,5))[0],'held',ratio(s(a,2,5),s(a,1,5))[0])
A,B_,C_=(ratio(s('N',i),s('X',i)) for i in(1,0,2));print('N / X: real',A[0],'| rebuilt with ages',B_[0],'| held x time',C_[0]);x=ratio(s('X',0),s('X',1))[1];print('x','PASS' if 0 else '');0 and print('TEST 0b','PASS' if abs(x-1)<=.1 and B_[1]>1 and abs(B_[1]-A[1])<=.05 else 'FAIL')

# p143: only blocks that END within the text's reach in both arms (and within new token 4,480)
for name,cap in(('reach',10**9),('4480',4480)):
    e={g:min([Y.plan(a,.5,'N4',len(TX[g]['prompt_ids']))[1]-len(TX[g]['prompt_ids']) for a in 'XN']+[cap]) for g in G};o={}
    for i in(1,0,2): o[i]=ratio(*[[R[a,g][i][:max(0,e[g]//128-j0_(a,g))].sum() for g in G] for a in 'NX'])[0]
    print(name,'N / X real',o[1],'ages',o[0],'held',o[2],'reach',min(e.values()),max(e.values()))
