"""read122.py (host): step 122, frozen reading: price103 on WikiText-2 (own / drawn labels), 55 heads against 57 controls per byte and the 7 MB plan"""
exec(open(__file__.replace('read122','read120')).read().split("V={}")[0]);V={}
for t in('draw','own'):
    Z=[np.load(A+f'E-0191/out/f/p122_{t}_{r}.npz') for r in('0-8','8-16')];n=[len(z_['rids']) for z_ in Z];assert n==[8,8],n
    for k in'GI':
        y=np.concatenate([z_['st_'+k] for z_ in Z])
        for nm,w in(('conversion',y[...,0]),('later writes',y[...,1:].sum(-1)),('both',y.sum(-1))):
            m=lambda s:np.nanmean(w[s],(0,1)).reshape(768,5);x=m(slice(None));o=DP.dp(x,6997856);r=(ra(x),ra(m(slice(0,None,2))),ra(m(slice(1,None,2))),int((o[q]>=hx[q]).sum()));V[k,t,nm]=r
            print(f'{k} {t:4s} {nm:13s} 55/57 per byte {r[0]:.2f} halves {r[1]:.2f} {r[2]:.2f} | plan keeps {r[3]} of 55, {(o[c]>=hx[c]).sum()} of 57; widths {np.bincount(o,minlength=5).tolist()}; share of I7 total {x[a,i7].sum()/np.nanmean(y.sum(-1),(0,1)).reshape(768,5)[a,i7].sum():.2f}')
for k in'GI': u=V[k,'own','both'];print('FROZEN',k,':','TEXT' if min(u[1:3])>=2 and u[3]>=35 else 'NOT TEXT' if u[0]<=1.3 else 'PARTLY')
