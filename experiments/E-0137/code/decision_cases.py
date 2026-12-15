"""E-0137 decision cases + known-answer contrast through analyze137.py (run in gs15 aqrl_main env128a). usage: python decision_cases.py <outdir>
Synthetic pu rows on the 240 frozen items x 4 seeds (n_in 100, n_gen 8000, no cap hits). Cases: (a) D>G clear -> accept; (b) D<G clear -> defeat; (c) equal -> unconfirmed; (d) D peak > 96 (state bytes +6 MB) -> not_qualified even with D>>G;
(e) G peak < D peak - 3 (G state bytes -6 MB... via dargs/gargs) -> not_qualified; (f) a G seed missing for 10 items -> incomplete; (g) D>G but lower bound <= 0 (small gap) -> unconfirmed; (h) known-answer: p_D=.80 vs p_G=.60 -> mean diff within 3 SE of +20."""
import json, sys, os, subprocess, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
items = json.load(open('/SSD/actquant_rloop/E-0137/items/e137_math240.json')); rng = np.random.default_rng(5)
def rows(arm, p, drop=0):
    f = f'{out}/{arm}.jsonl'
    with open(f, 'w') as fo:
        for n, x in enumerate(items):
            for k in range(4):
                if drop and n < drop and k == 3: continue
                fo.write(json.dumps(dict(id=x['id'], k=k, value=float(rng.random() < p), hit_cap=False, n_in=100, n_gen=8000)) + '\n')
    return f
D0 = 'K3 DK93 20004192'; G0 = 'K3 JG20 19998304'; Dhi = 'K3 DK93 32004192'; Glo = 'K3 JG20 13998304'
cases = {'a_accept': (.75, .65, D0, G0, 0, 'accept'), 'b_defeat': (.60, .75, D0, G0, 0, 'defeat'), 'c_equal': (.70, .70, D0, G0, 0, 'unconfirmed'), 'd_Dpeak_over96': (.80, .60, Dhi, 'K3 JG20 32004192', 0, 'not_qualified'),
         'e_Gpeak_low': (.80, .60, D0, Glo, 0, 'not_qualified'), 'f_missing_seed': (.80, .60, D0, G0, 10, 'incomplete'), 'g_small_gap': (.705, .70, D0, G0, 0, 'unconfirmed'), 'h_known20': (.80, .60, D0, G0, 0, 'accept')}
res = {}
for c, (pd, pg, da, ga, drop, exp) in cases.items():
    fd, fg = rows('D_' + c, pd), rows('G_' + c, pg, drop)
    cmd = ['python', '/SSD/actquant_rloop/E-0137/code/analyze137.py', '--items', '/SSD/actquant_rloop/E-0137/items/e137_math240.json', '--d', fd, '--g', fg, '--dargs', da, '--gargs', ga, '--reservation', '/SSD/actquant_rloop/E-0128/code125/reservation.json', '--nseeds', '4', '--out', f'{out}/v_{c}.json']
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL); v = json.load(open(f'{out}/v_{c}.json'))
    res[c] = dict(expected=exp, actual=v['verdict'], diff=round(v['mean_diff_pt'], 2), lo=round(v['lower95_onesided'], 2), hi=round(v['upper95_onesided'], 2), pkD=round(v['peak_D_MB'], 1), pkG=round(v['peak_G_MB'], 1), n_items=v['n_items'], pass_=exp == v['verdict'])
res['h_known20']['known_answer_ok'] = abs(res['h_known20']['diff'] - 20) < 3 * 1.2 + 1
json.dump(res, open(f'{out}/decision_cases.json', 'w'), indent=1); print(json.dumps(res, indent=1))
