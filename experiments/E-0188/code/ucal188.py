"""E-0188 ucal188: static value-side bases for H2 (no eval history is read).
--mode lc: L_c = top-8 eigenvectors per (GDN layer, value head) of the pooled value-side Fisher sum mean_S G G^T over the 16 E-0185 Exp-0
  calibration histories (sens185 files sens_e0_*.npz: G = G16 * sc[layer], C prompts, free generations, n >= 128), trace-normalised per
  history and head before pooling (no history dominates). Disjoint from every eval history (different prompt batch slice).
--mode lw: L_w = top-8 right singular vectors of each value head's column block W[:, h V:(h+1) V] of linear_attn.out_proj (gradient-free;
  plan v1 definition, norm weight not folded in; the overlap with the norm-weighted variant is reported as a diagnostic).
usage: ucal188.py --mode lc --inp sens_e0_*.npz --out cal/lc.npz ;  ucal188.py --mode lw --model DIR --out cal/lw.pt"""
import argparse, glob, json, os, re, time, numpy as np


def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', required=True); p.add_argument('--inp', nargs='*'); p.add_argument('--model'); p.add_argument('--out', required=True)
    a = p.parse_args(); t0 = time.time()
    if a.mode == 'lc':
        M = None
        for f in a.inp:
            z = np.load(f); G16, sc = z['G16'], z['sc']                                  # [S, T, NL, H, V], [NL]
            S_, T, NL, H, V = G16.shape
            Mh = np.zeros((NL, H, V, V), np.float64)
            for j in range(NL):
                Gj = (G16[:, :, j].astype(np.float32) * sc[j]).reshape(S_ * T, H, V).transpose(1, 0, 2)   # [H, n, V]
                Mh[j] = np.matmul(Gj.transpose(0, 2, 1), Gj) / S_
            tr = np.trace(Mh, axis1=-2, axis2=-1)[..., None, None]
            Mh = Mh / np.maximum(tr, 1e-300); M = Mh if M is None else M + Mh
            print(f'[ucal188] lc {os.path.basename(f)} T {T} {time.time() - t0:.0f}s', flush=True)
        lam, U = np.linalg.eigh(M)
        U = U[..., ::-1][..., :8].copy(); lam = lam[..., ::-1]
        share4 = float((lam[..., :4].sum(-1) / lam.sum(-1)).mean())
        np.savez(a.out, U=U.astype(np.float32), lam=lam[..., :8].astype(np.float32), files=np.array([os.path.basename(f) for f in a.inp]), top4_share=share4)   # numpy only (cluster CPU job)
        print('[ucal188] lc top-4 Fisher share (mean over heads)', round(share4, 4), flush=True)
    elif a.mode == 'lw':
        import torch
        from safetensors import safe_open
        idx = json.load(open(f'{a.model}/model.safetensors.index.json'))['weight_map']
        keys = sorted([k for k in idx if re.fullmatch(r'model\.language_model\.layers\.(\d+)\.linear_attn\.out_proj\.weight', k)], key=lambda k: int(k.split('.')[3]))
        nkeys = {k.replace('out_proj', 'norm'): None for k in keys}
        Us, Un, ov = [], [], []
        for k in keys:
            with safe_open(f'{a.model}/{idx[k]}', 'pt') as f: W = f.get_tensor(k).double()                  # [hidden, H V]
            kn = k.replace('out_proj', 'norm')
            with safe_open(f'{a.model}/{idx[kn]}', 'pt') as f: wn = f.get_tensor(kn).double()               # [V]
            V = wn.shape[0]; H = W.shape[1] // V
            Wh = W.reshape(W.shape[0], H, V).permute(1, 0, 2)                                                 # [H, hidden, V]
            _, _, Vh = torch.linalg.svd(Wh, full_matrices=False); U = Vh.transpose(-1, -2)[..., :8]          # right singular vectors [H, V, 8]
            _, _, Vn = torch.linalg.svd(Wh * wn, full_matrices=False); Un_ = Vn.transpose(-1, -2)[..., :8]
            Us.append(U.float()); Un.append(Un_.float()); ov.append(float(((U[..., :4].transpose(-1, -2) @ Un_[..., :4]) ** 2).sum((-2, -1)).mean() / 4))
        torch.save(dict(U=torch.stack(Us), Unorm=torch.stack(Un), keys=keys, overlap4_norm=ov), a.out)
        print(f'[ucal188] lw {len(keys)} layers, H {H}; mean overlap (rank 4) with norm-weighted variant {np.mean(ov):.3f}', flush=True)


if __name__ == '__main__': main()
