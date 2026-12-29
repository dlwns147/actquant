"""decay290.py (host): right share of the line being written, by 128-token block around X's end (6,285), for Z, X, P, M, L; and when X's state heads and KV went down before it"""
t=open('grade269b.py').read();exec(t[:t.index("for c in 'HK':\n    for a in NM: read")].replace("read('Z','q179t68Xz')",''))
nl=lambda s:s.count('\n')
E=list(range(5005,6926,128))
for k,n in(('Z','68Xz'),('X','69XH'),('P','50WPH'),('M','50WMH'),('L','50WLH'),('X-on','50WXH')):
    r={int(q['group'].split('_')[1]):q['gen'] for q in map(json.loads,open(G.D+f'E-0194/b/q179t{n}.jsonl'))};C=np.zeros((M.NI,len(E)));N=np.zeros_like(C)
    for i in range(M.NI):
        for j,e in enumerate(E): s=T.decode(r[i][:e]);C[i,j]=(G.one(*I[i],s)[:,4]>0).sum();N[i,j]=nl(s)
    d=np.diff(C,axis=1).sum(0);m=np.maximum(np.diff(N,axis=1).sum(0),1);print(k,'right a line written, blocks ending at',' '.join(f'{e}:{100*a/b:.0f}' for e,a,b in zip(E[1:],d,m)))
