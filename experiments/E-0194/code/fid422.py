# fid422.py (step 422, files only): WHY does a state code with less error (once in 9, KL .3-.4) give fewer right answers? Share of texts ENDED by a fixed number of written tokens, before memory matters, against the model whose state and KV are NOT coded (W4 alone, step 408, vLLM, fresh draws)
# Account: coding at every write makes texts END SOONER than the uncompressed model; the faithful code is late because the model is late. Then Of ~ W4 alone, and every write > both
import json,os,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side';g=np.random.default_rng(0)
R=lambda f:json.load(open(B+f+'.json'))['rows'] if os.path.exists(B+f+'.json') else None
for c,hs in(('r',(2000,3000,4000)),('u',(5000,6000,7000,8000)),('v',(8000,10000,12000))):
    A={'W4 alone':R(f'408_{c}')}
    for r in('50','60'):
        for a in('Og','Ov','Of','Oz'): A[f'{a}.{r}']=R(f'_q179{c}{r}{a}')
    A={k:v for k,v in A.items() if v};I=sorted({k[:-2] for k in A['W4 alone']});T={i:A['W4 alone'][i+'#1']['task'] for i in I}
    for t in('math','zebra'):
        J=[i for i in I if T[i]==t];print(c,t,len(J))
        for h in hs:
            E={k:np.array([np.mean([bool(v[i+s]['stopped']) and v[i+s]['n']<=h for s in('#1','#2')]) for i in J])*100 for k,v in A.items()};ix=g.integers(len(J),size=(5000,len(J)))
            print('   ended by',h,'|',' | '.join(f'{k} {e.mean():.1f}'+('' if k=='W4 alone' else ' (%+.1f [%.1f, %.1f])'%((e-E['W4 alone']).mean(),*np.percentile((e-E['W4 alone'])[ix].mean(1),(2.5,97.5)))) for k,e in E.items()))
