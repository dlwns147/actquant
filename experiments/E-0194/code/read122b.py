"""read122b.py (host): step 122b, frozen reading in plan.md (added 16:27): the 16 maths texts of step 120 priced at s = 512 (own labels)"""
exec(open(__file__.replace('read122b','read120')).read().split("V={}")[0])
Z=[np.load(A+f'E-0191/out/f/p103_KIVI_s0_{r}_own512.npz') for r in('0-8','8-16')];n=[len(z_['rids']) for z_ in Z];assert n==[8,8] and all(z_['s'].tolist()==[512] for z_ in Z),n
for k in'GI':
    y=np.concatenate([z_['st_'+k] for z_ in Z]);assert np.isfinite(y).all()
    for nm,w in(('conversion',y[...,0]),('later writes',y[...,1:].sum(-1)),('both',y.sum(-1))):
        m=lambda s:w[s].mean((0,1)).reshape(768,5);x=m(slice(None));o=DP.dp(x,6997856);kp=int((o[q]>=hx[q]).sum());print(f'{k} {nm:13s} 55/57 per byte {ra(x):.2f} halves {ra(m(slice(0,None,2))):.2f} {ra(m(slice(1,None,2))):.2f} | plan keeps {kp} of 55, {(o[c]>=hx[c]).sum()} of 57')
    if k=='G': print('FROZEN:','START' if kp>=25 else 'TEXT' if kp<=10 else 'BOTH')
