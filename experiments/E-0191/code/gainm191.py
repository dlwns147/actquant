"""gainm191.py = gain191.py for the trim only, with the gain of the MATRIX part (out/coef/PLAN_mat.npz gmat, brg191c.py) in place of the whole state's gain; heads whose stored matrix is not a shrunk copy (gmat < -0.2, near-empty matrices) are left alone.
gain191.py: per-head gain of one write (out/coef/PLAN.npz gamma) put INTO exact rows or taken OUT of the deployed state; imported before a driver. E191_GAIN=add:PLAN: after every write, state of all FP32-mode rows x (1 + gamma_h). E191_GAIN=trim:PLAN: after every write, the stored column scales of every head below 16 bits x 1 / (1 + gamma_h) in float16 (no extra bytes; the queue is not touched). Run as a script = br190.py with this patch"""
import os, sys
import br190 as BN, torch, numpy as np
MODE, PLAN = os.environ['E191_GAIN'].split(':'); g = np.nan_to_num(np.load(f'/SSD/actquant_rloop/E-0191/out/coef/{PLAN}_mat.npz')['gmat'].astype(np.float32)); OFF = g < -.2; g[OFF] = 0; print('[gainm191] heads left alone', int(OFF.sum()), flush=True); assert MODE == 'trim' and g.shape == (24, 32) and np.abs(g).max() < .2; ST = dict(n=0); b0 = BN.EI.build
if MODE == 'trim': assert PLAN in os.environ['E168_PLAN'], (PLAN, os.environ['E168_PLAN'])
def build(*a, **k):
    eng, ctx = b0(*a, **k); st0 = eng.step; G = torch.tensor(1 + g, device=eng.dev); V = {}
    def step(sl, toks, m=None):
        lg = st0(sl, toks, m); A = sl.state['S']
        for z, (j, d) in enumerate(A.items()):
            if MODE == 'add': d['f32'].mul_(torch.where((d['mode'] == 0)[:, None], G[z][None], 1.)[:, :, None, None])
            else:
                if j not in V:
                    v = torch.ones(d['aux'].shape[1], device=eng.dev); n = 0
                    for h, (b, co, ao, nb, na) in enumerate(eng.state_store.lay[j].heads):
                        if b < 16: assert na == (640 if b == 2 else 256), (b, na); v[ao + na - 128:ao + na] = 1 / G[z, h]; n += 1
                    V[j] = v; print(f'[gainm191] layer {z}: {n} heads trimmed', flush=True) if z == 0 else None
                d['aux'].copy_((d['aux'].float() * V[j]).to(d['aux'].dtype))
        ST['n'] += 1; return lg
    eng.step = step; return eng, ctx
BN.EI.build = build
if __name__ == '__main__': sys.modules['gainm191'] = sys.modules['__main__']; BN.main(); print(f"[gainm191] {MODE} {PLAN} steps {ST['n']} gamma mean {g.mean():.5f}", flush=True)
