src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0151/code/calib.py').read().split("plans = json.load")[0]
exec(src)
def jsd_t(w, t):
    C.dK = {j: t * EPS[(j, 'K', w[j][0])] for j in range(NL)}; C.dV = {j: t * EPS[(j, 'V', w[j][1])] for j in range(NL)}
    with torch.no_grad(): z = agg(run()[S0:T - 1])
    C.dK = {}; C.dV = {}
    q = z.softmax(1); m = (P0 + q) / 2
    j = 0.5 * (P0 * (P0.clamp_min(1e-30) / m).log()).sum(1) + 0.5 * (q * (q.clamp_min(1e-30) / m).log()).sum(1)
    return j
w = [[3, 3]] * 8
for t in (0.02, 0.05, 0.2, 0.5, 1.0):
    j = jsd_t(w, t); print('K3V3 t', t, 'JSD', float(j.mean()), 'per-512 blocks', [round(float(j[i:i+512].mean()) * 1e3, 2) for i in range(0, 2030, 512)], flush=True)
# only K / only V at t=1
for kind in 'KV':
    C.dK = {j: EPS[(j, 'K', 3)] for j in range(NL)} if kind == 'K' else {}; C.dV = {j: EPS[(j, 'V', 3)] for j in range(NL)} if kind == 'V' else {}
    with torch.no_grad(): z = agg(run()[S0:T - 1])
    q = z.softmax(1); m = (P0 + q) / 2
    print(kind, 'only t=1 JSD', float((0.5 * (P0 * (P0.clamp_min(1e-30) / m).log()).sum(1) + 0.5 * (q * (q.clamp_min(1e-30) / m).log()).sum(1)).mean()), flush=True)
    C.dK = {}; C.dV = {}
# relative residual per layer
for j in range(NL): print(j, 'K rel err b3', float(EPS[(j,'K',3)].norm()/REC[j][0].norm()), 'V', float(EPS[(j,'V',3)].norm()/REC[j][1].norm()), 'K absmax', float(REC[j][0].abs().max()))
