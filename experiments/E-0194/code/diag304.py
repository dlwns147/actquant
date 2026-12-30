"""diag304.py: what the arms of step 304 write apart from the required lines (post hoc, tokens read, not a verdict)"""
import json,numpy as np,re,collections,sys
import grade304 as g
G=g.G;D={}
for a in('XZ','XL','FL'):
    D[a]={int(r['group'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/q179t69{a}.jsonl'))}
for a in D:
    n=[];dup=[];junk=[]
    for i,r in D[a].items():
        t=g.T.decode(r['gen']);L=[x for x in t.split('\n') if x.strip()];n.append(len(L));dup.append(len(L)-len(set(L)));ends=len(L)
    print(a,'lines written',np.mean(n),'median',np.median(n),'exact duplicates',np.mean(dup),'max',max(n),'texts short of 700 lines at own end',sum(x<700 for x in n),'last-line quantiles',np.quantile(g.A[a][3],[0,.1,.25,.5,.75]))
i=int(np.argmin(g.A['XL'][3]-g.A['FL'][3]));print('text',i,{a:g.A[a][3][i] for a in D})
for a in D: L=g.T.decode(D[a][i]['gen']).split('\n');print('---',a,len(L),*L[:3],'...',*L[g.A[a][3][i]-2:g.A[a][3][i]+8],'...',*L[-4:],sep='\n')
print('=====B')
# a text BREAKS when it writes 3 or more non-empty lines that are not of the asked form 'n. X: a +/- b = c'
F=re.compile(r'^\s*\d+\. [A-Z]: -?\d+ [+-] \d+ = -?\d+\s*$');B={}
for a in D:
    B[a]=np.zeros(100,bool);pos=[]
    for i,r in D[a].items():
        L=[x for x in g.T.decode(r['gen']).split('\n') if x.strip()][:-1];bad=[j for j,x in enumerate(L) if not F.match(x)];B[a][i]=len(bad)>=3
        if B[a][i]: pos.append(bad[0])
    print(a,'texts that break',B[a].sum(),'first bad line, quartiles',np.quantile(pos,[.25,.5,.75]) if pos else '')
dd={(a,b):g.right(a)-g.right(b) for a,b in(('FL','XL'),('XZ','XL'),('FL','XZ'))}
for k,v in dd.items():
    b=B[k[0]]|B[k[1]];print(k,'all',g.ci(v),'| either breaks n',b.sum(),'share of the sum',round(v[b].sum()/100,2),'| neither breaks n',(~b).sum(),'mean %.1f'%v[~b].mean() if (~b).any() else '')
