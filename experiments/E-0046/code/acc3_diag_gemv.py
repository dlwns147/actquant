"""E-0046 acc3 diagnostic: kivi_gemv.gemv_forward_cuda (inner-dim, g64, 4-bit) vs the dequantized reference at several IC.
check_gpu.py (E-0045, unchanged) uses IC=768 and fails (rel 4.5). The kernel (csrc/gemv_cuda.cu gemv_kernel_g64) indexes
scales / zeros with a padded row stride sf_w = ceil(ceil(IC/64 / 8) / 2) * 2 * 8 and loops in tiles of 1024 IC, so a
[OC, IC/64] scale tensor matches only when IC % 1024 == 0. This runs the same quantizer / packer as check_gpu.py at
IC in {768, 1024, 4096} and at IC=768 with the scales / zeros padded to sf_w columns.
Output: one JSON line per case + results/acc3/diag_gemv.json."""
import json, os, sys
import torch
sys.path.append(os.path.join(os.getcwd(), 'quant/kivi_utils'))
import kivi_gemv
from new_pack import pack_tensor


def quant(w, bits, gs):
    OC, IC = w.shape; wg = w.view(OC, IC // gs, gs)
    mx, mn = wg.max(-1)[0], wg.min(-1)[0]; scale = (mx - mn) / (2 ** bits - 1)
    q = ((wg - mn.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp_(0, 2 ** bits - 1).round_().to(torch.int32)
    deq = (q.half() * scale.unsqueeze(-1) + mn.unsqueeze(-1)).view(OC, IC)
    return q.view(OC, IC).contiguous(), scale, mn, deq


def rel(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-12))


out = []
with torch.inference_mode():
    for IC, pad in [(768, False), (768, True), (1024, False), (4096, False)]:
        torch.manual_seed(0); B, OC, GS, BIT = 8, 128, 64, 4
        inp = torch.randn(B, IC, device='cuda', dtype=torch.float16); w = torch.randn(OC, IC, device='cuda', dtype=torch.float16)
        q, scale, mn, deq = quant(w, BIT, GS)
        ng = IC // GS; sf_w = -(-(-(-ng // 8)) // 2) * 2 * 8
        if pad:
            z = torch.zeros(OC, sf_w - ng, device='cuda', dtype=torch.float16)
            scale = torch.cat([scale, z], 1).contiguous(); mn = torch.cat([mn, z], 1).contiguous()
        o = kivi_gemv.gemv_forward_cuda(inp, pack_tensor(q, BIT, 1), scale, mn, BIT, GS); torch.cuda.synchronize()
        r = {'IC': IC, 'scale_cols': scale.shape[1], 'sf_w_kernel': sf_w, 'padded': pad,
             'rel_err_vs_dequant_ref': rel(o, inp.float() @ deq.float().T), 'finite': bool(torch.isfinite(o).all())}
        r['ok'] = r['rel_err_vs_dequant_ref'] < 1e-2 and r['finite']
        print(json.dumps(r), flush=True); out.append(r)
print('device', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), 'torch', torch.__version__)
json.dump(out, open('/NAS/SJ/actquant/rloop/experiments/E-0046/results/acc3/diag_gemv.json', 'w'), indent=1)
