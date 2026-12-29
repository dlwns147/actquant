"""read252.py (host): step 252 by mk252.py's frozen rule (strict parser as frozen) and by the benchmark's grade (p122)"""
import json,collections,numpy as np
s=open('read245.py').read();i=s.index('K={};G={}');exec(s[:i]);R=B+'results/side_246_';O={}
for c,n in(('z','both late (248)'),('x','both early (250)'),('g','slow late, fast early'),('h','fast late, slow early')):
    J={k.split('|')[1]:v for k,v in json.load(open(R+c+'b60.json')).items()};C=collections.Counter();gr={}
    for z in '01':
        E={x['rid']:x for x in json.load(open(SP+f'q179c50V_{c}b60{z}.json'))['rows']}
        for l in open(B+f'q179c50V_{c}b60{z}.jsonl'):
            x=json.loads(l);r=E[x['rid']];m=r['meta']
            if m['task']!='zebra': continue
            g=m['gold'];g=eval(g) if isinstance(g,str) else g;C[kind(x,g)]+=1;p=len(r['prompt_ids'])+len(r['hist']);k=x['rid'].split('_')[0]+'#'+x['rid'][-1];gr[k]=(J[k]['right']>0,-(-(p+1)//128)*128-p)
    N=sum(C.values());O[c]=gr;v=np.array(list(gr.values()));print(f'{n:24} n {N} unparsable {100*C["noparse"]/N:.1f} % | benchmark right {100*v[:,0].mean():.1f} %; with 65 to 128 answer tokens before the late rise {100*v[v[:,1]>64,0].mean():.1f} | not ended {C["notended"]} wrong grid {C["wrong"]}')
I=sorted({k.split('#')[0] for k in O['z']});G=np.random.default_rng(252).integers(0,len(I),(10000,len(I)))
for a,b in(('x','g'),('x','h'),('g','h'),('g','z'),('h','z')):
    w=[[float(O[a][i+s][0])-float(O[b][i+s][0]) for s in('#1','#2') if i+s in O[a]] for i in I];S=np.array([sum(q) for q in w]);n=np.array([len(q) for q in w]);t=100*S[G].sum(1)/n[G].sum(1);print(a,'-',b,'right %+.1f [%.1f, %.1f]'%(100*S.sum()/n.sum(),*np.percentile(t,[2.5,97.5])))
