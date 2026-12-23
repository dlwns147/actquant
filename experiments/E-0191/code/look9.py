import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'
for p in ('HX1017','DB7'):
    z=np.load(D+f'sp_{p}.jsonl.gain.npz'); a=z['acc'].astype(float).sum((0,3)); m=z['mat'].astype(float).sum(0); g=m[...,0]/m[...,1]; ch=a[...,7]/m[...,1]; sw=a[...,6]/a[...,7]; ex=a[...,2]/a[...,7]
    l=np.load(D+f'lf_{p}.jsonl.life.npz')['s'].astype(float).sum((0,2)); L=[1,2,4,8,16,32,64,128,256]
    print('##',p)
    for lo,hi in ((.03,.2),(.003,.03),(.0005,.003),(0,.0005)):
        k=(-g>=lo)&(-g<hi); print(lo,hi,int(k.sum()),'|U-O|^2/|om|^2',np.median(ch[k]).round(4),'<e,O-U>/|O-U|^2',np.percentile(sw[k],(25,50,75)).round(3),'|e|^2/|O-U|^2',np.median(ex[k]).round(2))
