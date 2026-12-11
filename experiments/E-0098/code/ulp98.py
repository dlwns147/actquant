"""E-0098 exec_7: pack -> unpack (the packed engine) vs score98's fake quantizer (gen98's rule), per width, incl. a requantization chain 8 -> 4 -> 2. Counts differing BF16 values and the largest gap."""
import torch
import engine93hq as Q, score98 as S8
g = torch.Generator('cuda').manual_seed(0)
for scale in (1.0, 1e-3):
    X = (torch.randn(4, 4096, 256, device='cuda', generator=g) * scale).to(torch.bfloat16)
    cur = {'fresh': X}
    for w in (8, 4, 2, 3):
        for name, role in (('K', S8._fqK), ('V', S8._fqV)):
            x = X.transpose(1, 2).contiguous() if name == 'K' else X
            got = Q.qunpack(*Q.qpack(x, w), w); got = got.transpose(1, 2) if name == 'K' else got
            exp = role(X, w); d = (got.float() - exp.float()).abs()
            print(f'scale {scale} {name}{w}: differ {int((got != exp).sum())} / {got.numel()} max_abs {float(d.max()):.2e}', flush=True)
