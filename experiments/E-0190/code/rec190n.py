"""rec190n.py: attempt 2 of stage 5 (plan.md): squared norm of the residual stream each GDN layer's output is added to, on the same recorded rows and window steps as rec190w.
Residual = the input of the decoder layer's input_layernorm (h in h + mixer(norm(h))). Kept from the layer's last call and booked when rec190w's norm hook names the (row, step) of its window. Writes OUT.resid.npz: rids, n [rows, 24], h2 [rows, 24] = mean over the window of |h|^2.
Also checks that the mixer output it saw is what is added: |layer input + mixer output - post-attention-norm input| / |..| (max over calls). usage as rec190w.py"""
import argparse, torch, numpy as np
import rec190w as W
LAST = {}; ACC = {}; CHK = [0.0, 0]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a, _ = p.parse_known_args(); on0, reg0, save_rows = W.on_norm, W.register, {}

    def on_norm(R7, mod, j, x, z, store):
        rec = getattr(R7, 'REC', None); act = list(getattr(rec, 'pend', {}).get(j, None) or []) if rec is not None else []
        on0(R7, mod, j, x, z, store)
        h = LAST[j]
        for r, i in act:
            assert h.shape[0] > r and h.shape[1] == 1, tuple(h.shape); e = ACC.setdefault(str(rec.rows[r]['rid']), torch.zeros(2, 24, dtype=torch.float64, device=h.device)); e[0, j] += 1; e[1, j] += h[r, 0].double().pow(2).sum()

    def register(model, R7, store=W.STORE, nl=24, cls='Qwen3_5GatedDeltaNet'):
        reg0(model, R7, store, nl, cls); mods = sorted((m for m in model.modules() if type(m).__name__ == cls), key=lambda m: m.layer_idx); par = {}
        for m in model.modules():
            for c in m.children():
                if type(c).__name__ == cls: par[id(c)] = m
        for j, m in enumerate(mods):
            L = par[id(m)]; assert hasattr(L, 'input_layernorm') and hasattr(L, 'post_attention_layernorm'), type(L).__name__; O = {}
            L.input_layernorm.register_forward_pre_hook(lambda _m, x, j=j: LAST.__setitem__(j, x[0].detach()))
            m.register_forward_hook(lambda _m, x, y, O=O: O.__setitem__('y', (y[0] if isinstance(y, tuple) else y).detach()))

            def chk(_m, x, j=j, O=O):
                if CHK[1] < 480 and O['y'].shape == LAST[j].shape:
                    s = LAST[j].float() + O['y'].float(); CHK[0] = max(CHK[0], float((s - x[0].detach().float()).norm() / s.norm())); CHK[1] += 1
            L.post_attention_layernorm.register_forward_pre_hook(chk)
    W.on_norm, W.register = on_norm, register; W.main()
    k = sorted(ACC); z = np.stack([ACC[r].cpu().numpy() for r in k]); assert (z[:, 0] == z[0, 0, 0]).all() and CHK[1] > 0 and CHK[0] < 2e-2, (z[:, 0].min(), z[:, 0].max(), CHK)
    np.savez(a.out + '.resid.npz', rids=np.array(k), n=z[:, 0], h2=z[:, 1] / z[:, 0]); print(f'[rec190n] {len(k)} rows, {int(z[0, 0, 0])} steps, residual check {CHK[0]:.2e} over {CHK[1]} calls; mean |h|^2 by layer', (z[:, 1] / z[:, 0]).mean(0).round(1).tolist(), flush=True)


if __name__ == '__main__': main()
