"""testfrac186.py: matched_removal column-prefix rounding vs --frac_match, light- and heavy-column residuals (addendum B2)."""
import torch, h186
g = torch.Generator().manual_seed(0); H, K, V = 256, 128, 128; perm = torch.randperm(V, generator=g)
for name, sc in (('light', torch.ones(1, H, 1, V)), ('heavy', torch.exp(2.5 * torch.randn(1, H, 1, V, generator=g)))):
    E = torch.randn(1, H, K, V, generator=g) * sc; B = h186.rand_basis(H, K, 8, g, 'cpu')[None]
    T = torch.minimum(.02 * (E * E).sum((-2, -1)), h186.proj_energy(E, B))
    for fr in (False, True):
        h186.FRAC = fr; d, a = h186.matched_removal(E, B, T, perm); rem = (d * d).sum((-2, -1))
        print(name, 'frac' if fr else 'prefix', 'removed/target %.4f' % (rem.sum() / T.sum()), 'heads short >2%% %.3f' % (rem < .98 * T).float().mean())
        if fr: assert abs(rem.sum() / T.sum() - 1) < 1e-3 and (rem < .98 * T).float().mean() == 0
print('PASS')
