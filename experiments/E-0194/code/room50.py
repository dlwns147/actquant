"""room50.py (host): ROOM inside the 5-bit form's length limit at .50: right % of every arm of the .60 table (few or no cuts by then) counted only up to the limit of H at .50, beside H, Op, X at .50. Same items, two seeds. Post hoc; .60 arms are not uncompressed"""
import json,os,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';L=lambda c,r,a:json.load(open(B+f'E-0194/b/results/side_q179{c}{r}{a}.json'))['rows']
for c in 'ruv':
    g={}
    for s in '01':
        for x in json.load(open(B+f'E-0191/specs/q179{c}50H{s}.json'))['rows']:p=len(x['prompt_ids']);g[p]=min(p+x['n_end'],128*x['meta']['pmk']['nb']+127)-p
    H=L(c,50,'H');J=sorted({i[:-2] for i in H});I=np.random.default_rng(0).integers(0,len(J),(20000,len(J)))
    m=lambda R:np.array([sum(R[j+q]['right']*(R[j+q]['n']<=g[R[j+q]['p']]+1) for q in('#1','#2'))/2 for j in J])*100
    h=m(H);print(c,'H .50',h.mean(),'median limit',int(np.median(list(g.values()))))
    for r,a in((50,'Op'),(50,'X'),(60,'Op'),(60,'X'),(60,'N'),(60,'T'),(60,'H'),(60,'E'),(60,'I'),(60,'W')):
        try:v=m(L(c,r,a))
        except(FileNotFoundError,KeyError):continue
        d=(v-h)[I].mean(1);print(f'   {r} {a:2s} {v.mean():5.1f}  minus H {v.mean()-h.mean():+5.1f} [{np.percentile(d,2.5):.1f}, {np.percentile(d,97.5):.1f}]')
