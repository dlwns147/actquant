"""E-0092 unit test (vLLM venv): the hook's paged-cache path (kvq.step_index + kvq.quantize_layer) vs the project
KIVIFakeCache reference (ref_kivi.py output). Three requests share a shuffled paged cache (block 16); A and B are
prefilled together, then decode; C is prefilled mid-run inside a decode batch. Reports per request / layer / tensor the
max abs difference and the fraction of differing elements."""
import sys, json, torch
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
import kvq
ref = torch.load(sys.argv[1]); out = sys.argv[2]
LAY = ref['layers']; L = len(LAY); BS = 16; NB = 400
kvq.configure(dict(k=[list(x['k']) for x in LAY], v=[list(x['v']) for x in LAY]))
kc = torch.zeros(L, NB, BS, 8, 128, dtype=torch.bfloat16, device='cuda'); vc = torch.zeros_like(kc)
perm = torch.randperm(NB, generator=torch.Generator().manual_seed(0)).tolist(); nxt = iter(perm)
data = {k: dict(K=v['K'].cuda(), V=v['V'].cuda()) for k, v in ref['data'].items()}
st = {n: dict(n0=p, N=p + d, done=0, blocks=[]) for n, (p, d) in ref['req'].items()}
order = ['A', 'B', 'C']; start = dict(A=0, B=0, C=50)
step = 0
while any(s['done'] < s['N'] for s in st.values()):
    act = [n for n in order if step >= start[n] and st[n]['done'] < st[n]['N']]
    ql = [(st[n]['n0'] if st[n]['done'] == 0 else 1) for n in act]
    qsl = [0]
    for q in ql: qsl.append(qsl[-1] + q)
    for n, q in zip(act, ql):                                  # allocate blocks, write FP K / V of the new tokens
        s = st[n]; a, b = s['done'], s['done'] + q
        while len(s['blocks']) * BS < b: s['blocks'].append(next(nxt))
        for p in range(a, b):
            blk, off = s['blocks'][p // BS], p % BS
            kc[:, blk, off] = data[n]['K'][:, :, p]; vc[:, blk, off] = data[n]['V'][:, :, p]
        s['done'] = b
    mb = max(len(st[n]['blocks']) for n in act)
    bt = torch.tensor([st[n]['blocks'] + [0] * (mb - len(st[n]['blocks'])) for n in act], device='cuda', dtype=torch.int32)
    qslt = torch.tensor(qsl + [qsl[-1]] * 2, device='cuda', dtype=torch.int32)              # padded like vLLM
    sl = torch.tensor([st[n]['done'] for n in act] + [0], device='cuda', dtype=torch.int32)
    sl = sl[:len(act)]
    idx = kvq.step_index(qslt[:len(act) + 1], sl, bt, qsl[-1], BS)
    for l in range(L):
        kvq.quantize_layer(l, kc[l], vc[l], idx, BS)
    step += 1
rows = []
for n, s in st.items():
    pos = torch.arange(s['N'])
    blk = torch.tensor([s['blocks'][p // BS] for p in pos.tolist()]); off = pos % BS
    for l in range(L):
        for t, C in (('K', kc), ('V', vc)):
            got = C[l][blk, off].transpose(0, 1).float().cpu(); want = ref['ref'][n][t][l].float()
            d = (got - want).abs()
            rows.append(dict(req=n, layer=l, bits=LAY[l][t.lower()], tensor=t, n=s['N'], max_abs=d.max().item(), frac_diff=(d > 0).float().mean().item(),
                             ref_changed=(want != data[n][t][l].float().cpu()).float().mean().item(), quant_err_rms=(want - data[n][t][l].float().cpu()).pow(2).mean().sqrt().item()))
json.dump(rows, open(out, 'w'), indent=0)
for r in rows: print(r)
print('steps', step, 'stats', kvq.STATS, 'ALL_EXACT', all(r['max_abs'] == 0 for r in rows))
