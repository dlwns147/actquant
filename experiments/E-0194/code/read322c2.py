"""read322c2.py = read322c.py, counter texts of Nemotron (6,656-token prompts) in four parts of 16 arms, since 33 rows did not fit the card (r4135). KEY (host): step 322 b (b), rank over single cuts; rule in mk322b.py"""
import json,sys,numpy as np,sol322b as S
from scipy.stats import spearmanr as sp
D=S.D;key=sys.argv[1];I=json.load(open(f'../info322_{key}.json'));s,k,_=S.rates([f'pr322b_{key}_{i}' for i in range(4)],I['B']);s,k=s.mean(0)[:,:,-1],k.mean(0)[:,:,:,-1];M={}
for i,t in enumerate(I['A']):
    for p in(['ap','aq','bp','bq'] if key=='nemo4b' and i in(0,4,6) else 'ab'):
        z=np.load(D+f'E-0194/b/rs322_{key}_{i}{p}.jsonl.kl.npz')
        for n,y in zip(json.loads(str(z['names'][0]))[1:],z['kl'][0][1:]): M.setdefault(n,[]).append(float(np.nanmean(y)))
nb=np.mean([(I['prompt'][t]+1536)/128 for t in I['A']]);N=list(M);F=np.array([s[tuple(map(int,n.split('|')[1:]))] if n[0]=='s' else k[tuple(map(int,n.split('|')[1:]))]*nb for n in N]);Y=np.array([M[n] for n in N]);y=Y.mean(1);w=np.random.default_rng(0).multinomial(8,[1/8]*8,2000)/8;ok=[]
for nm,ix in(('state',[i for i,n in enumerate(N) if n[0]=='s']),('KV',[i for i,n in enumerate(N) if n[0]=='k']),('all',list(range(len(N))))):
    r=sp(F[ix],y[ix])[0];b=[sp(F[ix],Y[ix]@q)[0] for q in w];ok.append(r>=.6);o=np.argsort(F[ix]);q=np.array_split(np.array(ix)[o],4);print(f'{nm}: {len(ix)} units, rank {r:.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}]; by quarter of forecast: forecast {[float("%.2g"%F[j].mean()) for j in q]} measured {[float("%.2g"%y[j].mean()) for j in q]}; sum measured / forecast {y[ix].sum()/F[ix].sum():.2f}')
print('(b, rank)','PASS' if ok[0] and ok[1] else 'FAIL')
