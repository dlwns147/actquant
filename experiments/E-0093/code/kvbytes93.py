"""E-0093 step 11: KV bytes per token, stored layout of engine93sp2 vs the search_tf5 formula (utils/func.py compute_memory _q_mem),
split into the two differences: 3-bit word padding (10 codes per int32: wpw(3) = 13 words per 128) and partial V scale groups.
python kvbytes93.py <log with an '[acc] cfg <name> {json}' line> ..."""
import json, sys
wp = lambda d, b: -(-d // (32 // b))
for f in sys.argv[1:]:
    for ln in open(f):
        if not ln.startswith('[acc] cfg '): continue
        name, js = ln[10:].split(' ', 1); K = json.loads(js); th = K['think']
        tot = dict(meas=0., form=0., k_pad=0., v_pad=0., v_group=0.)
        for kp, vp, kb, kg, vb, vg in zip(K['kp'], K['vp'], K['kb'], K['kg'], K['vb'], K['vg']):
            dk = 128 - (kp if th else 0); dv = 128 - (vp if th else 0)
            mk = dk * (wp(128, kb) * 4 / 128 + 4 / kg); mv = wp(dv, vb) * 4 + -(-dv // vg) * 4
            fk = dk * kb / 8 + dk / kg * 4; fv = dv * vb / 8 + dv / vg * 4
            tot['meas'] += 8 * (mk + mv); tot['form'] += 8 * (fk + fv)
            tot['k_pad'] += 8 * dk * (wp(128, kb) * 4 / 128 - kb / 8); tot['v_pad'] += 8 * (wp(dv, vb) * 4 - dv * vb / 8)
            tot['v_group'] += 8 * (-(-dv // vg) * 4 - dv / vg * 4)
        tot['ratio'] = tot['meas'] / tot['form']; tot['ratio_without_3bit_padding'] = (tot['meas'] - tot['k_pad'] - tot['v_pad']) / tot['form']
        print(name, json.dumps({k: round(v, 4) for k, v in tot.items()}))
