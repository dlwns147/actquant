"""wt120.py (host, post hoc): is the 55 / 57 ratio of the deployed-write price a matter of horizon? squared S1w (signed sum of <L, e> of the writes of one part of the window) per write, by part: early writes see up to 2,048 later reads, late ones few"""
exec(open(__file__.replace('wt120','read120')).read().split("V={}")[0])
for t in('','_own'):
    Z=[np.load(A+f'E-0191/out/f/p103_KIVI_s0_{r}{t}.npz') for r in('0-8','8-16')]
    y=np.concatenate([z_['st_S1w'] for z_ in Z])**2;P_=[1,64,192,768,1024]
    m=lambda w:np.nanmean(w,(0,1)).reshape(768,5)
    print(t or 'draw','S1w^2 by write part (conv, 0-64, 64-256, 256-1024, 1024-2048): 55/57 per byte',[round(ra(m(y[...,i])),2) for i in range(5)],'cost of 55 per write',[f'{x_[q,i7[q]].sum()/n:.2e}' for i,n in enumerate(P_) for x_ in[m(y[...,i])]],'57',[f'{x_[c,i7[c]].sum()/n:.2e}' for i,n in enumerate(P_) for x_ in[m(y[...,i])]])
    y=np.concatenate([z_['st_S1r'] for z_ in Z])**2;print('   by read part (0-64, 64-256, 256-1024, 1024-2048)',[round(ra(m(y[...,i])),2) for i in range(4)],'cost of 55 per read token',[f'{x_[q,i7[q]].sum()/n:.2e}' for i,n in enumerate(P_[1:]) for x_ in[m(y[...,i])]],'57',[f'{x_[c,i7[c]].sum()/n:.2e}' for i,n in enumerate(P_[1:]) for x_ in[m(y[...,i])]])
    y=np.concatenate([z_['st_S1'] for z_ in Z])**2;print('   S = S1^2',round(ra(m(y)),2))
