"""E-0128 p5 costs v2 (CPU): raw v1 unit deltas -> noise-floored, monotone, tie-break-to-precision costs.
- no zero clip: the top option of every unit (KV 4 bit, state fp32) = 0 (the A0 reference); every demoted option >= EPS (noise floor, 2e-6 ~ 1.7 x the sd of the fp16-state column, which is ~lossless)
- cummax along the width order (a narrower option never looks cheaper than a wider one: measurement noise)
- + DELTA * option index: ties go to the higher precision."""
import numpy as np, os
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
EPS = 2e-6; DELTA = 1e-8
def v2(path=os.path.join(RES, 'costs_v1.npz')):
    z = np.load(path); out = []
    for k in ('kv_raw', 'st_raw'):
        r = z[k].copy(); c = np.zeros_like(r)
        c[:, 1:] = np.maximum(r[:, 1:], EPS); c = np.maximum.accumulate(c, axis=1); c += DELTA * np.arange(r.shape[1])[None, :]; c[:, 0] = 0.0; out.append(c)
    return out
