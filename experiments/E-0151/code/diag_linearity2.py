src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0151/code/calib.py').read().split("plans = json.load")[0]
exec(src)
w = [[3, 3]] * 8
def zt(t):
    C.dK = {j: t * EPS[(j, 'K', w[j][0])] for j in range(NL)}; C.dV = {j: t * EPS[(j, 'V', w[j][1])] for j in range(NL)}
    with torch.no_grad(): z = agg(run()[S0:T - 1])
    C.dK = {}; C.dV = {}; return z
for t in (0.005, 0.02, 0.05):
    zp, zm = zt(t), zt(-t)
    d1 = (zp - zm) / 2; d2 = (zp + zm) / 2 - Z0
    w1 = lambda u: float(((P0 * u * u).sum(1) - (P0 * u).sum(1) ** 2).mean() / 8)
    print('t', t, 'quad(odd/linear part)', w1(d1), '/t^2', w1(d1) / t**2, 'quad(even part)', w1(d2), 'quad(zp-Z0)/t^2', w1(zp - Z0) / t**2, flush=True)
