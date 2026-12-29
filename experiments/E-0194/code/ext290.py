"""ext290.py (host; p139, FROZEN 12-30 05:2x before arm M's output): lines right that are written between X's end (token 6,285) and token 6,797 of the counters, before arm M's last block sends 128 heads to 2 bit; each text graded on its first 6,285 and first 6,797 tokens
 M KEEPS CONTENT if its added right lines are at least half of the uncut model's (Z), text bootstrap told; else its extra tokens are length only and kept rows end under this recipe whatever N4 says about ending"""
t=open('grade269b.py').read();exec(t[:t.index("for c in 'HK':\n    for a in NM: read")].replace("read('Z','q179t68Xz')",''))
import os
A={}
for k,n in(('Z','68Xz'),('X','69XH'),('L','50WLH'),('S','50WSH'),('P','50WPH'),('M','50WMH'),('X-on','50WXH')):
    f=G.D+f'E-0194/b/q179t{n}.jsonl'
    if not os.path.exists(f): continue
    r={int(q['group'].split('_')[1]):q['gen'] for q in map(json.loads,open(f))};A[k]=np.array([[(G.one(*I[i],T.decode(r[i][:e]))[:,4]>0).sum() for e in(6285,6797)] for i in range(M.NI)])
for k,v in A.items():
    d=v[:,1]-v[:,0];b=W@d/1.0;z=A['Z'][:,1]-A['Z'][:,0];q=(W@d)/(W@z);print(f'{k}: right by 6,285 {v[:,0].sum()} | added by 6,797 {d.sum()} = {d.sum()/z.sum():.2f} [{np.percentile(q,2.5):.2f}, {np.percentile(q,97.5):.2f}] of the uncut')
