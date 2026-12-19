"""E-0169 p1 hardware-cost microbench (torch, unfused): carry add-ons vs the DB7 tile work for width-2 heads at decode batch N rows x 491 heads.
(1) the four dependent batched mat-vecs of the 2 power iterations on fp32 tiles [N*491,128,128]; (2) one elementwise pass (A(X+C) outer-product add + residual) over the tile; (3) the DB7 reference-fit tile pass for comparison (Triton fit_parts, not the engine kernel).
usage: bench169.py N"""
import sys, time, torch
import ref169base as RF
N = int(sys.argv[1]); H = 491; dev = 'cuda'
R = torch.randn(N * H, 128, 128, device=dev)
v = torch.randn(N * H, 128, device=dev); u = torch.randn(N * H, 128, device=dev)
def t(f, n=5):
    f(); torch.cuda.synchronize(); s = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - s) / n * 1e3
mv = lambda: torch.bmm(R, v[..., None])
mvt = lambda: torch.bmm(R.transpose(1, 2), u[..., None])
def power():
    vv = v
    for _ in range(2):
        uu = torch.bmm(R, vv[..., None])[..., 0]; uu = uu / uu.norm(dim=-1, keepdim=True)
        sv = torch.bmm(R.transpose(1, 2), uu[..., None])[..., 0]; vv = sv / sv.norm(dim=-1, keepdim=True)
    return uu, sv
X = torch.randn(N * H, 128, 128, device=dev)
def elem(): return X + u[..., None] * v[..., None, :] - R
bits = torch.full((H,), 2, dtype=torch.int32, device=dev); w = torch.rand(H, 128, device=dev) + .5
Xf = torch.randn(N, H, 128, 128, device=dev)
fit = lambda: RF.fit_parts(Xf, bits, w)
res = dict(N=N, heads=H, tile_MB=N * H * 128 * 128 * 4 / 1e6, matvec_ms=t(mv), matvecT_ms=t(mvt), power2_ms=t(power), elementwise_ms=t(elem), ref_fit_ms=t(fit))
print(res)
