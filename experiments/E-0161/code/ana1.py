import torch, sys
W = {}
for p in ['G7','DB7','a','b','d']:
    o = torch.load(f'results/h_{p}.pt'); rows = []
    for j, r in o['layers'].items():
        nz = r['nz'].long(); bits = r['bits']      # [S,R,H]
        for h, b in enumerate(bits):
            if b >= 16: continue
            rows.append((j, h, b, nz[:, :, h].sum().item(), nz[:, :, h].sum((1)).tolist()))
    W[p] = rows
    print('==', p)
    for w in (2,3,4,6,8):
        rw = sorted([x for x in rows if x[2]==w], key=lambda x:-x[3]); tot = sum(x[3] for x in rw)
        if tot==0: print(w,'total 0, heads',len(rw)); continue
        c=0;n=0
        for x in rw:
            c+=x[3]; n+=1
            if c>=0.99*tot: break
        print(f'width {w}: heads {len(rw)} total {tot} heads for 99%: {n}  top5:', [(x[0],x[1],x[3]) for x in rw[:5]])
torch.save(W,'results/W.pt')
