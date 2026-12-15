import torch,sys
a=torch.load('/SSD/actquant_rloop/E-0126/p10/ls/f32.pt'); b=torch.load('/SSD/actquant_rloop/E-0126/p10/ls/lsinf.pt')
for k in a['sig']:
    x,y=a['sig'][k],b['sig'][k]
    d=[float((x['tv'][i]-y['tv'][i]).abs().max()) for i in range(640)]
    g=[x['gen'][i]==y['gen'][i] for i in range(640)]
    print(k,'maxabs step0..5',[round(v,4) for v in d[:6]],'gen_equal frac',sum(g)/640,'first gen diff',g.index(False) if False in g else None, 'ti eq',[bool(torch.equal(x['ti'][i],y['ti'][i])) for i in range(4)])
