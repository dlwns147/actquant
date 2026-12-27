"""read157.py [PREFIX] (host, numpy only): step 157a, the reading frozen in plan.md. Input E-0194/b/j157_{0..3}.jsonl.{r157,j107}.npz (folder: R157_DIR), panel140/N8.json
Token u of a text = its u-th written token (0 = the one the prompt's logits choose); S(u) = share of the 400 N8 originals (len1, len2), lengths x 8192 / 12288, that write more than u tokens
 damage of a text and schedule = sum S(u) KL(R || schedule) / sum S(u), nats a token; of a schedule = mean over texts. Second column = the same with p_R - p of the text's token, over tokens where R gives it .9 or more
 PASS if JS / JK has its 95 % interval above 1 (10,000 draws of texts) AND Spearman(- damage, accuracy) over the seven is >= .7. DEAD if the interval is below 1 or Spearman < .4. Else OPEN. The second column gets the same words; it may replace KL only if it passes and KL does not, told as chosen afterwards
AMENDMENT of 12-27 15:52, before any output: to go on to 157b as a price it also needs (1) CONTROLLED TIMING: JI / JK (same KV widths, only the state's moment differs) above 1 with its paired 95 % interval, and JS / JK above 1. JL / JK and JI / JS are printed without verdict. (2) RIVAL: mean bytes in use, same weights, with its Spearman (more bytes = better). (3) lowering tokens of every schedule and text beside N8's. (4) THIRD COLUMN, diagnosis only: change of the log-odds of </think> against R, over tokens before the text's own </think>
R157_TEXTS=0 leaves out the table by text"""
import sys,os,glob,json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';B=os.environ.get('R157_DIR',D+'b/');pre=sys.argv[1] if len(sys.argv)>1 else 'j157';ACC=dict(S=54.0,K=78.2,JS=83.5,JI=84.0,JK=88.0,JL=89.0,JC=89.8);A=list(ACC)
F=sorted(glob.glob(B+pre+'_[0-3].jsonl.r157.npz'));assert len(F)==4 or len(sys.argv)>1,('not complete',len(F));Z=[dict(np.load(f).items()) for f in F];Q=[dict(np.load(f.replace('.r157.','.j107.')).items()) for f in F]
N=json.load(open(D+'panel140/N8.json'));N=N if isinstance(N,list) else N['items'];ln=np.array([x[k] for x in N for k in('len1','len2')])*8192/12288;S=(ln[None]>np.arange(8192)[:,None]).mean(1);print(f'S from {len(ln)} originals of N8, scaled lengths {ln.min():.0f} to {ln.max():.0f}, median {np.median(ln):.0f}; S at 0, 2,048, 4,096, 6,144, 7,680:',S[[0,2048,4096,6144,7680]].round(3).tolist())
T=[];V={a:[] for a in A};P={a:[] for a in A};W={a:[] for a in A};BY={a:[] for a in A+['R']};TH={a:[] for a in A};nth=0;R1=[];TOP={a:[] for a in A};EV={a:[] for a in A};nw=8192//512
for z,q in zip(Z,Q):
    g,ar=z['group'],z['arms'];assert q['rids'].tolist()==z['rids'].tolist()
    for t in dict.fromkeys(g.tolist()):
        i={a:int(np.nonzero((g==t)&(ar==a))[0][0]) for a in A+['R']};p,n=int(z['plen'][i['R']]),int(z['n_end'][i['R']]);s=slice(p-1,p-1+n);w=S[:n];assert not z['kl'][i['R'],s].any() and np.isfinite(z['kl'][list(i.values()),s]).all();T.append(t);r=z['pr'][i['R'],s].astype(float);on=r>=.9;R1.append((r.mean(),on.mean(),(on*w).sum()/w.sum()))
        tp=int(z['tepos'][i['R']]);nth+=tp>=0;o=np.arange(p,p+n)<(tp if tp>=0 else 1<<30)      # the entry at position q belongs to token q + 1
        for a in A+['R']: b=q['ledger'][i[a],p+1:p+n].astype(float)+(7600384 if a=='JC' else 0);assert (b>0).all();BY[a].append((b*S[1:n]).sum()/S[1:n].sum())
        for a in A:
            e=(z['te'][i[a],s].astype(float)-z['te'][i['R'],s])[o];TH[a].append(((e*w[o]).sum()/w[o].sum(),e.mean()))
            k=z['kl'][i[a],s].astype(float);d=z['loss'][i[a],s].astype(float)[on];V[a].append(((k*w).sum()/w.sum(),k.mean()));P[a].append(((d*w[on]).sum()/w[on].sum(),d.mean()));W[a].append([k[b*512:b*512+512].mean() if n>b*512 else np.nan for b in range(nw)]);TOP[a].append(((z['top1'][i[a],s]!=z['top1'][i['R'],s])*w).sum()/w.sum())
            x=q['pw'][i[a],p+1:p+n];f=lambda m:int(np.argmax(m))+p+1 if m.any() else -1;c=int(q['state'][i[a]]);EV[a].append((c if a not in 'SK' else 0,f(x[:,1]>0),f((x[:,0]==0)&(x.sum(1)>0)),f(x[:,2]>0),f((x[:,2]>0)&(x[:,:2].sum(1)==0)),p))
n=len(T);assert len(set(T))==n and (n==32 or len(sys.argv)>1),n;ix=np.random.default_rng(157).integers(0,n,(10000,n));R1=np.array(R1);print(n,'texts; R gives the text\'s token on average',R1[:,0].mean().round(3),'; tokens at .9 or more',R1[:,1].mean().round(3),', weighted by S',R1[:,2].mean().round(3))
def rank(x): x=np.asarray(x,float);return np.array([(x<v).sum(-1)+((x==v).sum(-1)-1)/2 for v in x])
rho=lambda d,A_:(lambda a,b:float(np.corrcoef(a,b)[0,1]))(rank([-v for v in d]),rank([ACC[a] for a in A_]))
def ratio(X,j,a,b_):
    x,y=(np.array([v[j] for v in X[k]]) for k in(a,b_));c=np.percentile(x[ix].mean(1)/y[ix].mean(1),(2.5,97.5));return x.mean()/y.mean(),c[0],c[1],int((x>y).sum()),y.mean()>0
def price(X,j,frozen):
    """the amended conditions"""
    v={}
    for a,b_,nt in(('JI','JK','CONDITION (1), only the state\'s moment differs; accuracy +4.0 [1.0, 7.0] for JK'),('JS','JK','as frozen'),('JL','JK','no verdict; accuracy +1.0 for JL, open'),('JI','JS','no verdict; accuracy +0.5 for JI, open')): m,l,h,k,ok=ratio(X,j,a,b_);v[a+b_]=ok and l>1;print(f'  {a} / {b_} {m:.3f} [{l:.3f}, {h:.3f}], above in {k} of {n} texts ({nt})'+('' if ok else '; the divisor is not above 0: the ratio says nothing'))
    t=v['JIJK'];print(f'  AMENDED: controlled timing {"HOLDS" if t else "FAILS"}; frozen reading {frozen}; as a price of timing: '+('GO ON to 157b' if t and v['JSJK'] and frozen=='PASS' else 'NOT SHOWN, 157b is not built on it'));return t and v['JSJK'] and frozen=='PASS'
def read(X,j,nm,u):
    x=np.array([[v[j] for v in X[a]] for a in A]);m=x.mean(1);b=x[:,ix].mean(2);y=b[A.index('JS')]/b[A.index('JK')];c=np.percentile(y,(2.5,97.5));r=m[A.index('JS')]/m[A.index('JK')];h=rho(m,A);H=np.array([rho(v,A) for v in b.T[:2000]]);ok=m[A.index('JK')]>0;v='PASS' if ok and c[0]>1 and h>=.7-1e-9 else 'DEAD' if c[1]<1 or h<.4-1e-9 else 'OPEN'
    print(f'\n{nm}: '+'  '.join(f'{a} {u*w:.3f} [{u*lo:.3f}, {u*hi:.3f}]' for a,w,(lo,hi) in zip(A,m,np.percentile(b,(2.5,97.5),axis=1).T)));print(f'  order, least damage first: {" < ".join(A[i] for i in np.argsort(m))}; accuracy: {" > ".join(sorted(A,key=lambda a:-ACC[a]))}');print(f'  JS / JK {r:.3f} [{c[0]:.3f}, {c[1]:.3f}], JS above JK in {int((x[A.index("JS")]>x[A.index("JK")]).sum())} of {n} texts; Spearman {h:.3f} (over draws of texts {np.percentile(H,2.5):.2f} to {np.percentile(H,97.5):.2f}); without S and K {rho([m[A.index(a)] for a in A if a not in "SK"],[a for a in A if a not in "SK"]):.3f}'+('' if ok else '; JK is not above 0: the ratio says nothing'));return v
a=read(V,0,'KL x 1,000, weighted by S: THE READING',1000);print('FROZEN, KL:',a);ga=price(V,0,a);b=read(P,0,'SECOND COLUMN, probability lost x 1,000 at tokens where R gives .9 or more, weighted by S',1000);print('second column by the same words:',b);gb=price(P,0,b);print('  it may take the place of KL (CHOSEN AFTERWARDS)' if gb and not ga else '  it does not take the place of KL');print('\nVERDICTS 157a: frozen reading',a,'| amended, as a price of timing','GO ON' if ga else 'NOT SHOWN')
BM={a:np.mean(BY[a]) for a in BY};k=np.array([BY[a] for a in A]);h=np.array([rho(-v,A) for v in k[:,ix[:2000]].mean(2).T]);print('\nRIVAL, mean bytes in use (MB, weighted by S; JC with its real state): '+'  '.join(f'{a} {BM[a]/1e6:.2f}' for a in A+['R'])+f'\n  Spearman of bytes with accuracy {rho([-BM[a] for a in A],A):.3f} ({np.percentile(h,2.5):.2f} to {np.percentile(h,97.5):.2f}), JC at its charged bytes ({(BM["JC"]-7600384)/1e6:.2f}) {rho([-BM[a]+7600384*(a=="JC") for a in A],A):.3f}; KL {rho([np.mean([v[0] for v in V[a]]) for a in A],A):.3f}, second column {rho([np.mean([v[0] for v in P[a]]) for a in A],A):.3f}. Bytes in use, first over second: '+', '.join(f'{x}/{y} {BM[x]/BM[y]:.4f}' for x,y in(('JI','JK'),('JS','JK'),('JL','JK'),('JI','JS'))))
g=lambda v:(lambda v:f'{v.mean():+.4f} [{np.percentile(v[ix].mean(1),2.5):+.4f}, {np.percentile(v[ix].mean(1),97.5):+.4f}]')(np.array(v));print(f'\nTHIRD COLUMN, a diagnosis and no score: mean change of the log-odds of </think> against R, weighted by S ({nth} of {n} texts write </think>; only tokens before it): '+'  '.join(f'{a} {g([v[0] for v in TH[a]])}' for a in A)+'\n  all tokens alike: '+'  '.join(f'{a} {g([v[1] for v in TH[a]])}' for a in A))
print('\nbeside, not in the verdict: without S');read(V,1,'KL x 1,000, all tokens alike',1000);read(P,1,'probability lost x 1,000, all tokens alike',1000);print('\nfirst choice other than R\'s, share of tokens, weighted by S: '+'  '.join(f'{a} {np.mean(TOP[a]):.4f}' for a in A))
print('\nKL x 1,000 by written tokens, windows of 512 (S = mean weight there)\n  from   S     '+' '.join(f'{a:>8}' for a in A))
for w in range(nw):
    v=[np.array(W[a])[:,w] for a in A]
    if np.isfinite(v[0]).any(): print(f'  {w*512:5} {S[w*512:w*512+512].mean():.3f} '+' '.join(f'{1000*np.nanmean(x):8.2f}' for x in v))
f=lambda v:(lambda v:f'{int(np.median(v))} [{v.min()}, {v.max()}]' if len(v) else 'never')(np.array([x for x in v if x>=0]))
sys.path.append(os.path.dirname(os.path.abspath(__file__)));import mk157 as MK
N8=MK.places([len(x['prompt_ids']) for x in N],12288);wr=lambda v,l:(lambda v:'never' if not len(v) else f'{np.sort(v)[len(v)//2]} [{v.min()}, {v.max()}] = {np.sort(v)[len(v)//2]/l:.3f} [{v.min()/l:.3f}, {v.max()/l:.3f}]')(np.array([x for x in v if x>=0]))
print('\nWHERE EACH SCHEDULE LOWERS, from the runs, median [range]: cached tokens; written tokens = share of the 8,192 of the limit; N8 by the same rule, all 200 texts, share of 12,288. The shares differ because the 7.6 MB of the state do not scale with the limit')
for a in A:
    e=np.array(EV[a]);p=e[:,5]
    if a=='S': print('  S  HX1017 and 2 bit from the start');continue
    for nm,c,k in(('state to HX1017',0,0),('first KV block to 3 bit',1,1),('first KV block to 2 bit',3,2)):
        if a=='K' and k==0: print('  K  state HX1017 from the start');continue
        x=e[:,c];print(f'  {a:2} {nm}: cached {f(x)}; written {wr(np.where(x>=0,x-p,-1),8192)}; N8 {wr([v[k] for v in N8[a]],12288)}')
    print(f'     no block left at 4 bit {f(e[:,2])}, all at 2 bit {f(e[:,4])}')
if os.environ.get('R157_TEXTS')!='0':
    print('\nby text, cached tokens at state / first 3 bit / first 2 bit (-1 never): text, prompt, '+', '.join(a for a in A if a!='S'))
    for i,t in enumerate(T): print(f'  {t} {EV["K"][i][5]:4} '+'  '.join('/'.join(str(EV[a][i][c]) for c in(0,1,3)) for a in A if a!='S'))
