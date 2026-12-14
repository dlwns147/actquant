"""E-0130 step 4: slice-1 discrete-event shared-pool scheduler (MODEL ESTIMATE, labelled so everywhere).
Closed loop, B concurrent request slots (pool = B x 96 MB, so the per-request budget of every arm is the one its trace was generated under: the length traces
already contain the effect of the pool on output length / cap hits / KV demotions). Each decode step advances every live request by one token and costs
   T_step = T_other(b, c) + T_state(plan, b) + (KV demotion events in the step) x t_dem ; admission of a request costs t_pref once (serial, same for all arms).
T_state: measured bench130 (kernel ms per decode step, 24 GDN layers) log-interpolated in b; R32 / R16 at b < 128 use (bytes / 1.8 TB/s) / 0.8 (the measured 0.76-0.82
roofline fraction at R >= 128; R <= 64 measurements are L2-resident and not used for those two plans).
T_other(b, c): affine in b, plus attention scaled by b*c: scenario 'engine' (E-0126 p4d packed engine as measured, host overhead included): 20 + 0.168 b ms at c = c_prof (J engine
step 132 ms at B = 512 minus the state kernel 26 ms, intercept 20 ms assumed); scenario 'device' (non-state device time only, E-0126 p4 profile: 73 - 26 = 47 ms at B = 512): 5 + 0.082 b.
Attention part 8.9 ms x (b / 512) x (c / c_prof - 1) added (profile 8.9 ms at B = 512), c_prof = size-biased mean position of the J trace.
Preemption: none in any arm (rows' preempted = 0); demotion (evict round) cost t_dem = 2 x 62 MB / (1.8 TB/s x 0.5) = 0.14 ms (x10 sensitivity).
usage: python3 sim130.py records.json-dir out.json"""
import json, sys, math, random
import numpy as np
BENCH = json.load(open(sys.argv[1]))['rows']; ROWS = json.load(open(sys.argv[2])); OUT = sys.argv[3]
def tstate(plan, b):
    pts = sorted((r['R'], r['ms_step'], r['roofline_ms']) for k, r in BENCH.items() if r['plan'] == plan)
    if plan != 'J' and b < 128:       # L2-resident measurements below R=128 for the fp16 / fp32 plans
        r128 = [r for r in pts if r[0] == 128][0]; return r128[2] * b / 128 / 0.8
    xs = [math.log(p[0]) for p in pts]; ys = [math.log(p[1]) for p in pts]
    return math.exp(np.interp(math.log(b), xs, ys, left=None, right=None) if xs[0] <= math.log(b) <= xs[-1] else (ys[-1] + (math.log(b) - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])))
def run(reqs, plan, B, scen, c_prof, t_pref, t_dem, passes=8, seed=0):
    rng = random.Random(seed); order = []
    for p in range(passes):
        o = list(range(len(reqs))); rng.shuffle(o); order += o
    n_in = np.array([reqs[i][0] for i in order]); n_gen = np.array([reqs[i][1] for i in order]); val = np.array([reqs[i][2] for i in order]); ev = np.array([reqs[i][3] for i in order])
    N = len(order); nxt = 0; pos = np.zeros(B); tgt = np.zeros(B); live = np.zeros(B, bool); idx = -np.ones(B, int); t = 0.0
    done_t = np.zeros(N); evl = np.zeros(B)
    a0, a1 = (20.0, 0.168) if scen == 'engine' else (5.0, 0.082); ncomp = 0; steps = 0
    def admit():
        nonlocal nxt, t
        for s in np.where(~live)[0]:
            if nxt >= N: break
            idx[s] = nxt; pos[s] = n_in[nxt]; tgt[s] = n_in[nxt] + n_gen[nxt]; live[s] = True; t += t_pref; nxt += 1
    admit()
    while live.any():
        b = int(live.sum()); c = float(pos[live].mean())
        T = a0 + a1 * b + 8.9 * (b / 512) * (c / c_prof - 1) + tstate(plan, b)
        # demotion events: spread each row's evict_rounds uniformly over its generated tokens
        e = ev[idx[live]] / np.maximum(n_gen[idx[live]], 1); T += float(e.sum()) * t_dem
        t += T / 1e3; steps += 1; pos[live] += 1
        fin = live & (pos >= tgt)
        for s in np.where(fin)[0]: done_t[idx[s]] = t; ncomp += 1
        live[fin] = False
        admit()
    lo, hi = int(0.25 * N), int(0.75 * N); cs = np.sort(done_t); dt = cs[hi] - cs[lo]
    done_ord = np.argsort(done_t); first = done_ord[lo:hi]
    return dict(req_per_s=round((hi - lo) / dt, 4), correct_per_s=round(float(val[first].sum()) / dt, 4), tok_per_s=round(float(n_gen[first].sum()) / dt, 1), steps=steps)
if __name__ == '__main__':
    res = {}
    for B in (64, 128, 256):
        for scen in ('engine', 'device'):
            for arm, rows in ROWS['reqs'].items():
                reqs = [tuple(r) for r in rows]
                plan = {'fp32': 'R32', 'ALL16': 'R16', 'S20': 'J'}[arm.split('-')[1]]
                kw = dict(c_prof=ROWS['c_prof'], t_pref=ROWS['t_pref_s'])
                for tag, tdem in (('', 0.14e0), ('_dem10', 1.4)):
                    res[f'{arm}|B{B}|{scen}{tag}'] = run(reqs, plan, B, scen, t_dem=tdem, **kw)
        print('B', B, 'done', flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
