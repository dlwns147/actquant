"""tok83.py: review 1225-1545 D1 step 0: how many more tokens does A2F (seed 1, texts to 16,384) need to reach the right-by-8,192 rate of NM, NE, NA; all 634, maths, puzzles, 5-6 houses; 1 MB of state = 158 tokens (6,656 B each). Host"""
import os,sys
f=os.path.dirname(os.path.abspath(__file__))+'/score83.py';s=open(f).read();sys.argv=['x','read'];exec(s[s.index('import sys'):s.index("def ")].replace('__file__',repr(f)) if 'def ' in s[s.index("else: print(a,'not graded yet')"):] and False else s[s.index('import sys'):s.index("else: print(a,'not graded yet')")].replace('__file__',repr(f)))
I0=sorted(G['A2F']);r=lambda a,I,T:100*np.mean([G[a][k][0] and G[a][k][1]<=T and not G[a][k][2] for k in I])
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    o=[]
    for a in('NM','NE','NA'):
        for T in(4096,8192): t=next((x for x in range(T//2,16385,16) if r('A2F',I,x)>=r(a,I,T)),None);o.append(f'{a} by {T}: {r(a,I,T):.1f} (A2F {r("A2F",I,T):.1f}) = {None if t is None else t-T:+d} tokens')
    print(n,len(I),' | '.join(o))
