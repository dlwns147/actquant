"""haz150.py: how fast texts end per 1,000 tokens lived, joint arm against rival, by window (N8, N4; two seeds)"""
import speed150 as S
for c,k in(('b',1024),('a',512)):
    L=S.CL[c][3];V={'K':S.res(S.CL[c][0])}|{a:S.res(S.CL[c][1]+a) for a in('JS','JK')}
    if c=='b': V['P']=S.res('d40bP')
    print(S.CL[c][2],'ends per 1,000 tokens lived, by window; ratio to K')
    for w in range(2*k,L,2*k):
        o=[]
        for a,v in V.items(): T=sum(max(0,min(x[2],w+2*k)-w) for x in v.values())/1000;e=sum(x[1] and w<x[2]<=w+2*k for x in v.values());o.append((a,e/T))
        print(f'  {w:6d}-{w+2*k:6d}',*[f'{a} {h:.3f} ({h/o[0][1]:.2f})' for a,h in o])
