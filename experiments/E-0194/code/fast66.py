"""fast66.py: descriptive. For the compensated maps: old content lost (1-exp(a*min(mem,16384))) from the measured uniform-width laws under the compensation, by layer band and memory; published damage and closing effect E; which heads forget in the fast maps (HX1017, C9) and not in F1, and the reverse"""
import sys
R0='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';s=open(R0+'mk55.py').read();sys.argv=['x','dry'];exec(s[s.index('import sys'):s.index('for LB in')].replace("show(n,wd(f))","pass"))
import os
u=[f'U{w}u_lin.npz' for w in BW];print('compensated laws there:',[os.path.exists(C+f) for f in u])
A=np.stack([np.load(C+(f if os.path.exists(C+f) else f.replace('u_','_')))['a'].ravel() for f in u],1).astype(float);Q=1-np.exp(np.minimum(A,0)*np.minimum(mem,16384)[:,None])
P=dict(HC='E-0183/plans/HX1017.pt',C9u='E-0194/C9.pt',DB7u='E-0189/plans/DB7.pt',F1u='E-0194/F1.pt',A2u='E-0194/A2.pt',D9u='E-0194/D9.pt');W={k:wd(f) for k,f in P.items()};cl=dict(HC=55.5,C9u=54.2,F1u=47.1,A2u=39.0,D9u=36.6,DB7u=30.6)
mb=[(0,5),(5,40),(40,200),(200,1e9)];lb=[(0,8),(8,16),(16,24)]
for k in sorted(P,key=lambda k:-cl[k]):
    j=W[k];q=Q[np.arange(768),j];print(f'{k:5} closed 4K {cl[k]} E {at(e,j):+.2f} damage {at(dm,j):.2f} | heads losing over half, layers x memory:',' ; '.join(' '.join('%2d'%int((q[(mem>=m0)&(mem<m1)&(lay>=l0)&(lay<l1)]>.5).sum()) for m0,m1 in mb) for l0,l1 in lb),'| widths',dict(zip(*[z.tolist() for z in np.unique(bw[j],return_counts=True)])))
q={k:Q[np.arange(768),W[k]] for k in P};nm=lambda I:[(int(i)//32,int(i)%32,int(mem[i])) for i in I]
E=lambda k,I:round(float(e[I,W[k][I]].sum()),2);D=lambda k,I:round(float(dm[I,W[k][I]].sum()),2)
f=(q['HC']>.5)&(q['C9u']>.5);sl=(q['D9u']<.3)&(q['A2u']<.3)
a=np.where(f&(q['F1u']<.3))[0];b=np.where((q['HC']<.3)&(q['C9u']<.3)&(q['F1u']>.5))[0];c=np.where(f&sl)[0]
print('forget in HC and C9u, not in F1u:',len(a),nm(a));print('forget in F1u only:',len(b),nm(b));print('forget in HC and C9u, kept in D9u and A2u:',len(c),nm(c),'of these F1u forgets',int((q['F1u'][c]>.5).sum()))
print('damage by layer band (0-7,8-15,16-23):',{k:[round(float(dm[np.arange(768),W[k]][(lay>=x)&(lay<y)].sum()),2) for x,y in lb] for k in P})
