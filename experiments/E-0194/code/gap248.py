"""gap248.py (host): does an unparsable answer come from the answer tokens still written at 2 bit (n1 - </think>, 0 to 127 by chance of the block)? Closed puzzles of steps 246 (y), 248 (z), both cells: rate of unparsable by that gap; the gap is random given the text's length, so it is an intervention by chance"""
import json,numpy as np
s=open(__file__.rsplit('/',1)[0]+'/read245.py').read();i=s.index('K={};G={}');exec(s[:i])
A={}
for c in 'yz':
  for q in('b60','b50'):
    for z in '01':
        E={x['rid']:x for x in json.load(open(SP+f'q179c50V_{c}{q}{z}.json'))['rows']}
        for l in open(B+f'q179c50V_{c}{q}{z}.jsonl'):
            x=json.loads(l);e=E[x['rid']];m=e['meta']
            if m['task']!='zebra' or not x['stopped']: continue
            gd=m['gold'];gd=eval(gd) if isinstance(gd,str) else gd;p=len(e['prompt_ids']);k=len(e['hist']);g=-(-(p+k+1)//128)*128-p-k;A.setdefault(c,[]).append((g,k,kind(x,gd)=='noparse',len(x['gen'])-k))
rg=np.random.default_rng(0)
for c,v in A.items():
    v=np.array(v,float);f=v[:,2]>0;print({'y':'162 heads','z':'573 heads'}[c],'n',len(v),'unparsable',int(f.sum()))
    for n,j in(('answer tokens at 2 bit',0),('thinking tokens',1),('answer length',3)):
        qs=np.quantile(v[:,j],[0,.25,.5,.75,1]);r=[f[(v[:,j]>=a)&((v[:,j]<b)|(b==qs[-1]))].mean() for a,b in zip(qs[:-1],qs[1:])];d=v[f,j].mean()-v[~f,j].mean();pm=[v[(h:=rg.permutation(f)),j].mean()-v[~h,j].mean() for _ in range(4000)]
        print('  ',n,'quartile edges',qs.round().astype(int).tolist(),'rate %',(100*np.array(r)).round(1).tolist(),'permutation p %.3f'%np.mean(np.abs(pm)>=abs(d)))
