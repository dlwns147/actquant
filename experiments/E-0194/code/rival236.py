"""rival236.py (host): step 235 against rivals ALREADY at hand, read after the grading (post hoc): X's own squared price summed over the set, bytes, number of heads x bits, depth"""
import json,numpy as np,sched179 as S
from scipy.stats import spearmanr
x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));print('shape',st.shape,S.B)
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';t=json.load(open('../truth235.json'));F=json.load(open('../forecast235.json'));A='AWGQPVDFCJKLSTUYZ';U='JKLSTUYZ';L=[8,6,4,3,2]
sx={a:json.load(open(D+f'E-0191/specs/q179c50V_j{a}1.json'))['rows'][0]['meta']['tab'][0][1]['v'][0] for a in A};w={2:0,3:1,4:2}
st=np.asarray(st);ax=1 if st.shape[0]==768 else 0
P={}
P['X']={a:float((st[v[2],w[v[0]]] if ax else st[w[v[0]],v[2]]).sum()) for a,v in sx.items()}
P['bytes']={a:len(v[2])*(S.B[4]-S.B[w[v[0]]]) for a,v in sx.items()}
P['X, layers 0-17 only']={a:float(sum((st[h,w[v[0]]] if ax else st[w[v[0]],h]) for h in v[2] if h<576)) for a,v in sx.items()}
for n,p in [*P.items(),*[(k,F[k]) for k in('FK','DH','DS','RK')]]:
    print(f'{n:22s} 17: {spearmanr([p[a] for a in A],[-t[a] for a in A])[0]:.3f} unseen 8: {spearmanr([p[a] for a in U],[-t[a] for a in U])[0]:.3f} |',' '.join(f'{a}:{p[a]:.3g}' for a in sorted(A,key=lambda a:p[a])))
