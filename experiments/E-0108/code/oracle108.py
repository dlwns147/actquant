"""E-0108 exec_1 oracle, part 2 (copy of E-0098 oracle98v.py; + the group-set check of test108 dumps: every (layer, request) has exactly the groups
g with (g + 2) 128 <= last fed position, each coded once, the prompt's groups all at the prompt step (mode 1, s = 0: no chunked prefill).
Original header: E-0098 exec_17 oracle test, part 2 (tf5 env: env.sh, cd $TF5): compare test98v.py dumps with the project's codec functions.
KV  : stored == e61.fq_masked(K, b, 128, -2) / fq_asym(V, b, 128, -1) of the raw rotated bf16 group (= score98._fqK / _fqV at E98_KVG 128,
      which exec_14 showed equal to engine98j's packed stored values, bitwise); the set of quantized groups == the t_pack rule.
State (S5): prompt end: decoded store == statecodecs.fit_codes(x) (pivot heads x.half()), queue empty (logical == O).
      decode: decoded O' codes vs fit_codes(XO) (pivots XS.half()): engine98k's own check (not bitwise by design: 1-code differences on
      a few heads, other reduction order); queue: new (p, v) == statequant fp8_vec(A p_{1..7}), fp8_vec(beta k), shifted v + fp8_vec(v).
usage: python oracle98v.py <dump.pt> [...] -> prints a JSON summary per dump"""
import json, sys
import torch
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0067/code')
from e61 import fq_masked, fq_asym


def kv(D):
    b = D['kv_bits']; out = dict(records=len(D['kv']), values=0, k_differ=0, v_differ=0, raw_eq_stored_groups=0)
    per_layer = {}
    for r in D['kv']:
        k0 = r['k_raw'].permute(1, 0, 2)[None]; v0 = r['v_raw'].permute(1, 0, 2)[None]          # [1, nkv, 128 tokens, D]
        kr = fq_masked(k0, b, 128, -2, None)[0].permute(1, 0, 2); vr = fq_asym(v0, b, 128, -1)[0].permute(1, 0, 2)
        out['k_differ'] += int((kr.view(torch.int16) != r['k_st'].view(torch.int16)).sum()); out['v_differ'] += int((vr.view(torch.int16) != r['v_st'].view(torch.int16)).sum())
        out['values'] += kr.numel() + vr.numel(); out['raw_eq_stored_groups'] += int(torch.equal(r['k_raw'], r['k_st']))
        per_layer[r['layer']] = per_layer.get(r['layer'], 0) + 1
    last = [L + n - 2 for L, n in zip(D['prompt_lens'], D['n_tokens'])]          # last position fed (the final sampled token is never fed)
    exp = sum(len([g for g in range(0, 1000) if (g + 2) * 128 <= p]) for p in last)
    out.update(sampled_groups_per_layer=sorted(set(per_layer.values())), layers=len(per_layer))
    if 'kvg' in D:                                    # test108: all groups' ids
        import collections
        cnt = collections.Counter((l, b, g) for l, b, g, *_ in D['kvg']); per = collections.Counter(l for l, b, g in cnt)
        reqs = sorted({b for _, b, *_ in D['kvg']}); bad_prompt = 0
        for l, b, g, mode, e, s in D['kvg']:
            if mode == 1 and s != 0: bad_prompt += 1          # a prompt continuation chunk
        pl = sorted(D['prompt_lens']); n_prompt_groups = sum((L - 1) // 128 - 1 for L in pl)
        n_prompt_seen = len({(l, b, g) for l, b, g, mode, e, s in D['kvg'] if mode == 1}) / max(len(per), 1)
        out.update(groups_per_layer=sorted(set(per.values())), expected_groups_per_layer=exp, duplicates=sum(1 for v in cnt.values() if v > 1),
                   requests=len(reqs), prompt_groups_per_layer=n_prompt_seen, expected_prompt_groups_per_layer=n_prompt_groups, chunked_prompt_calls=bad_prompt)
    else: out.update(groups_per_layer=sorted(set(per_layer.values())), expected_groups_per_layer=exp)
    return out


def state(D):
    import statecodecs as C
    from statequant.methods_ext.gga import fp8_vec
    plan = torch.load('/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/gga_plan.pt', map_location='cpu')['plan']
    o = dict(prefill=dict(n=0, values=0, differ=0, queue_nonzero=0), decode=dict(n=0, values=0, differ=0, heads=0, heads_differ=0),
             queue=dict(values=0, p_differ=0, v_differ=0))
    for r in D['pre']:
        bits, w = plan[r['plan_key']]; x = r['x'].to(DEV); bits, w = bits.to(DEV), w.to(DEV)
        ref = C.fit_codes(x, bits, w, 32, None)[0]; piv = (bits == 16)[None, :, None, None]; ref = torch.where(piv, x.half().float(), ref)
        o['prefill']['n'] += 1; o['prefill']['values'] += ref.numel(); o['prefill']['differ'] += int((ref != r['O_dec'].to(DEV)).sum())
        o['prefill']['queue_nonzero'] += int((r['L_dec'] != r['O_dec']).sum())   # (test98v names: O_dec = _dec's 'out' = logical, L_dec = 'outo' = O)
    for r in D['st']:
        bits, w = plan[r['plan_key']]; x = r['XO'].to(DEV); bits, w = bits.to(DEV), w.to(DEV)
        r = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in r.items()}
        ref, z, r_full, c, integer = C.fit_codes(x, bits, w, 32, None); piv = (bits == 16)[None, :, None, None]
        ref = torch.where(piv, r['XS'].half().float(), ref)
        live = (~(bits == 16)).float()[None, :, None]; M = r['AP'].shape[1]
        fv = lambda cc, s: cc.view(torch.float8_e4m3fn).float() * s[..., None]
        gps = [fv(r['qp'][:, i], r['qps'][:, i]) for i in range(M)]; gvs = [fv(r['qv'][:, i], r['qvs'][:, i]) for i in range(M)]
        refL = ref                                              # logical state = O' + sum_j p_j v_j^T in queue order (state98f._dec, no FMA)
        for i in range(M): refL = refL + gps[i][..., None] * gvs[i][..., None, :]
        got = r['O_dec']; diff = got != refL                      # test98v's O_dec = _dec's logical output
        d = o['decode']; d['n'] += 1; d['values'] += ref.numel(); d['differ'] += int(diff.sum()); d['heads'] += diff.shape[0] * diff.shape[1]
        d['heads_differ'] += int(diff.flatten(2).any(-1).sum()); d['max_abs'] = max(d.get('max_abs', 0.0), float((got - refL).abs().max()))
        d['ref_max_abs'] = max(d.get('ref_max_abs', 0.0), float(refL.abs().max()))
        refp = [fp8_vec(r['AP'][:, i]) for i in range(1, M)] + [fp8_vec(r['PK']) * live]
        refv = [fv(r['qv_old'][:, i], r['qvs_old'][:, i]) for i in range(1, M)] + [fp8_vec(r['v']) * live]
        for i in range(M):
            o['queue']['p_differ'] += int((gps[i] != refp[i]).sum()); o['queue']['v_differ'] += int((gvs[i] != refv[i]).sum()); o['queue']['values'] += gps[i].numel() + gvs[i].numel()
    return o


for f in sys.argv[1:]:
    D = torch.load(f, map_location='cpu', weights_only=False)
    res = dict(dump=f, arm=D['arm'], prompt_lens=D['prompt_lens'], n_tokens=D['n_tokens'])
    if D['kv_bits'] is not None: res['kv'] = kv(D)
    if D['state'] == 'S2_GGA_PW': res['state'] = state(D)
    print(json.dumps(res))
