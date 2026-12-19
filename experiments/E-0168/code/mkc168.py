"""build st168d.py (st168c + operand-scaled distance dm2) = st168b.py + pivot (width-16) state-difference analysis: for every element where the packed decoded state differs from the reference's fp16 state in a pivot head, the exact float64 value y of AO + bk v (from the same decoded state and inputs),
the two fp16 neighbours (packed, reference) and the distance of y to their rounding midpoint in fp32 ulps of y. usage: python mkc168.py (on gs15, writes code/st168c.py)"""
s = open('/SSD/actquant_rloop/E-0168/code/st168b.py').read()
anchor = "                rec['state_neq'].append(((Op != ref['On']).sum((2, 3))).cpu())\n"
assert anchor in s
blk = anchor + '''                pvm = (bw == 16)
                if bool(pvm.any()):
                    hp = pvm.nonzero()[:, 0]; Od = O[:, hp].double(); kfd = ref['kf'][:, hp].double(); bkd = ref['bk'][:, hp].double(); ad = ref['a'][:, hp].double(); vd = va[t][:, hp].float().double()
                    tk = torch.einsum('nhk,nhkv->nhv', kfd, Od); y64 = ad[..., None, None] * (Od - bkd[..., None] * tk[:, :, None, :]) + bkd[..., None] * vd[:, :, None, :]
                    pk16 = Op[:, hp]; rf16 = ref['On'][:, hp]; neq = pk16 != rf16
                    PIV['elements'] += int(neq.numel()); PIV['neq'] += int(neq.sum())
                    PIV['ref_vs_y64_half_neq'] += int((y64.float().half().float() != rf16).sum()) ; PIV['ref_check_n'] += int(neq.numel())
                    if bool(neq.any()):
                        a_ = pk16[neq].double(); b_ = rf16[neq].double(); y_ = y64[neq]; lo_ = torch.minimum(a_, b_); hi_ = torch.maximum(a_, b_)
                        adj = torch.nextafter(lo_.half(), torch.full_like(lo_.half(), float('inf'))).double() == hi_
                        mid = (lo_ + hi_) / 2; dm = (y_ - mid).abs() / (2.0 ** -23 * y_.abs().clamp_min(1e-300))
                        PIV['adjacent'] += int(adj.sum()); PIV['not_adjacent'] += int((~adj).sum()); PIV['dm_gt8'] += int((dm > 8).sum()); PIV['dm_max'] = max(PIV['dm_max'], float(dm.max()))
                        sc_ = torch.maximum(torch.maximum(Od.abs(), (ad[..., None, None] * bkd[..., None] * tk[:, :, None, :]).abs()), y64.abs())[neq]; dm2 = (y_ - mid).abs() / (2.0 ** -23 * sc_.clamp_min(1e-300))
                        PIV['dm2_gt8'] += int((dm2 > 8).sum()); PIV['dm2_max'] = max(PIV['dm2_max'], float(dm2.max()))
                        PIV['dm_hist'] = [x + y for x, y in zip(PIV['dm_hist'], torch.histc(dm.clamp(max=15.99).float(), 16, 0, 16).int().tolist())] if PIV['dm_hist'] else torch.histc(dm.clamp(max=15.99).float(), 16, 0, 16).int().tolist()
                        if len(PIV['samples']) < 12:
                            ix = neq.nonzero()[:3]
                            for q_ in ix.tolist(): PIV['samples'].append(dict(layer=j, t=t, item=q_[0], head=int(hp[q_[1]]), k=q_[2], v=q_[3], packed=float(pk16[tuple(q_)]), ref=float(rf16[tuple(q_)]), y64=float(y64[tuple(q_)]), O=float(Od[q_[0], q_[1], q_[2], q_[3]]), dm_fp32ulp=float((y64[tuple(q_)] - (pk16[tuple(q_)].double() + rf16[tuple(q_)].double()) / 2).abs() / (2.0 ** -23 * y64[tuple(q_)].abs()))))
                    torch.save(PIV, sys.argv[3] + '.piv')
'''
s = s.replace(anchor, blk)
s = s.replace("U = 2.0 ** -24 ", "PIV = dict(elements=0, neq=0, ref_vs_y64_half_neq=0, ref_check_n=0, adjacent=0, not_adjacent=0, dm_gt8=0, dm_max=0.0, dm2_gt8=0, dm2_max=0.0, dm_hist=[], samples=[])\nU = 2.0 ** -24 ", 1)
open('/SSD/actquant_rloop/E-0168/code/st168d.py', 'w').write(s); print('ok', 'PIV = dict' in s)
