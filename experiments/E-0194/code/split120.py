"""split120.py (host): partner p59's split of step 120, all 16 texts (post hoc): the price of the first component (conversion of the exact state) and of the later writes, apart"""
exec(open(__file__.replace('split120','read120')).read().split("V={}")[0])
R=lambda k,t:[np.load(A+f'E-0191/out/f/p103_KIVI_s0_{g_}{t}.npz') for g_ in('0-8','8-16')]
for t in('','_own'):
    Z=R('G',t);print(t or 'draw',[ (len(z_['rid']) if 'rid' in z_ else [k for k in z_][:12]) for z_ in Z],Z[0]['st_G'].shape)
    for k in'GI':
        y=np.concatenate([z_['st_'+k] for z_ in Z])
        for n,w in(('conversion',y[...,0]),('later writes',y[...,1:].sum(-1)),('both',y.sum(-1))):
            m=lambda s:np.nanmean(w[s],(0,1)).reshape(768,5);x=m(slice(None));o=DP.dp(x,6997856)
            print(f'  {k} {n:13s} 55/57 per byte {ra(x):.2f} halves {ra(m(slice(0,None,2))):.2f} {ra(m(slice(1,None,2))):.2f} | plan keeps {(o[q]>=hx[q]).sum()} of 55, {(o[c]>=hx[c]).sum()} of 57; widths {np.bincount(o,minlength=5).tolist()}; share of the I7 total {(w.sum() and x[a,i7].sum()/np.nanmean(y.sum(-1),(0,1)).reshape(768,5)[a,i7].sum()):.2f}')
