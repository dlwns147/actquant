"""read97m.py (host): step 97m, frozen reading: 200 never-used hard maths, right by 8,192 with the enforced end at 7,392; laws Ra, K56, F16 against D0r, H0r (step 93); graded answers re-checked by value (geq.py's val, lb) in every arm"""
import os,re,math,json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';s=open(os.path.dirname(os.path.abspath(__file__))+'/geq.py').read();exec(s[s.index('def val(s)'):s.index('new={a:0')])
J=lambda f:{x['id']:x for x in map(json.loads,open(A+f))};F=json.load(open(A+'d93_forced.json'))['forced'];F.update(json.load(open(A+'d97_forced.json'))['forced']);V={};N={}
for a,n,d in(('D0r','n93D0r','d93D0r'),('H0r','n93H0r','d93H0r'),('EX','n93ZERO','d93ZERO'),('Ra','n97Ra','d97Ra'),('K56','n97K56','d97K56'),('F16','n97F16','d97F16')):
    R,P=J(f'rows_{n}_math.jsonl'),J(f'pu_{n}_math.jsonl');f={k[5:]:x for k,x in F[a if a in F else n[3:]].items() if k[:5]=='math|'};D=J(f'rows_{d}_math.jsonl') if os.path.exists(A+f'rows_{d}_math.jsonl') else {};assert len(R)==200;v={};ch=0
    for k,r in R.items():
        o=f[k]>0 if k in f else P[k]['value']>0 and P[k]['n_gen']<=8192 and not P[k]['hit_cap'];x=lb((D[k]['text'] if k in D else '') if k in f else r['text'].split('</think>')[-1] if P[k]['n_gen']<=8192 and not P[k]['hit_cap'] else '')
        if not o and x is not None: g,w=val(r['gold']),val(x);e=g is not None and w is not None and abs(g-w)<1e-6*max(1,abs(g));ch+=e;o=o or e
        v[k]=100.*bool(o)
    V[a]=v;N[a]=len(f);print(a,'right %.1f'%np.mean(list(v.values())),'forced',len(f),'corrected by value',ch,'| natural %.1f'%np.mean([100.*(P[k]['value']>0 and P[k]['n_gen']<=8192 and not P[k]['hit_cap']) for k in P]))
I=sorted(V['EX']);M={a:np.array([V[a][k] for k in I]) for a in V};ix=np.random.default_rng(0).integers(0,200,(10000,200));c=lambda d:(d.mean(),*np.percentile(d[ix].mean(1),(2.5,97.5)));q=lambda t:'%+.1f [%.1f, %.1f]'%t;g=(M['H0r']-M['D0r']).mean();print('H0r - D0r',q(c(M['H0r']-M['D0r'])));S={}
for a in('Ra','K56','F16'): d=c(M[a]-M['D0r']);S[a]=d[0]/g,d;print(a,'- D0r',q(d),'share %.2f'%S[a][0],'| - H0r',q(c(M[a]-M['H0r'])))
print('K56 - F16',q(c(M['K56']-M['F16'])));k,f=S['K56'],S['F16'];print('FROZEN: old content',"CARRIES SOLVING" if S['Ra'][1][1]>0 and S['Ra'][0]>=2/3 else 'not shown to carry solving','|','THE 56' if k[0]>=2/3 and k[1][0]-f[1][0]>=3 else 'THE 16' if f[0]>=2/3 and f[1][0]-k[1][0]>=3 else 'BOTH / OPEN')
