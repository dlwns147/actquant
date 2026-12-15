"""E-0137 decision cases through finalize.sh (the production verdict path), run from the rloop root on the login node. usage: python experiments/E-0137/code/decision_cases.py <local outdir> <gs15 dir under E-0132 (default cases137)>
Synthetic pu rows on the 240 frozen items x 4 seeds (n_in 100, n_gen 8000, no cap hits) are pushed to gs15; finalize.sh (FIN_MODE=case) runs analyze137.py with the measured arena file (results/smoke/arena.json, gating) and the ledger args.
Cases (expected verdict): a D>G clear -> accept; b D<G clear -> defeat; c equal -> unconfirmed; d gating D peak > 96 (arena +11 MB both arms, ledger args unchanged) -> unconfirmed (memory);
e gating G peak < D - 3 (G arena -6 MB, ledger unchanged) -> unconfirmed (memory); f a G seed missing for 10 items -> incomplete (exit 5); g D>G but lower bound <= 0 -> unconfirmed; h known answer p .80 vs .60 -> accept, diff within 3 SE of +20;
i ledger args fail (D state +12 MB) but gating passes -> accept (the ledger is report-only); j whole G arm missing -> finalize exit 4, no verdict; k G arm partial (one of four files... 10 items drop all seeds) -> incomplete."""
import json, sys, os, subprocess, numpy as np
P = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137'; CF = '/login2-data/leesangjun/.ssh/origin.conf'; out = sys.argv[1]; rd = sys.argv[2] if len(sys.argv) > 2 else 'cases137'
X = '/SSD/actquant_rloop/E-0132'; os.makedirs(out, exist_ok=True)
items = json.load(open(f'{P}/results/items/e137_math240.json')); rng = np.random.default_rng(5)
ssh = lambda c: subprocess.run(['ssh', '-n', '-F', CF, 'gs02-gs15', c], check=True)
scp = lambda a, b: subprocess.run(['scp', '-q', '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-F', CF, a, b], check=True)
ssh(f'mkdir -p {X}/{rd}')
def rows(f, p, drop_seed=0, drop_items=0):
    with open(f, 'w') as fo:
        for n, x in enumerate(items):
            for k in range(4):
                if drop_seed and n < drop_seed and k == 3: continue
                if drop_items and n < drop_items: continue
                fo.write(json.dumps(dict(id=x['id'], k=k, value=float(rng.random() < p), hit_cap=False, n_in=100, n_gen=8000)) + '\n')
base = json.load(open(f'{P}/results/smoke/arena.json'))
def arena(c, dD=0, dG=0):
    a = json.loads(json.dumps(base)); a['D93']['arena_bytes_2048'] += dD; a['G93']['arena_bytes_2048'] += dG; f = f'{out}/arena_{c}.json'; json.dump(a, open(f, 'w')); return f
D0 = 'K3 DK93 20004192'; G0 = 'K3 JG20 19998304'; Dled = 'K3 DK93 32004192'
# case: (pD, pG, dargs, gargs, dD, dG, drop_seed, drop_items, g_missing, expected verdict, expected exit)
cases = {'a_accept': (.75, .65, D0, G0, 0, 0, 0, 0, 0, 'accept', 0), 'b_defeat': (.60, .75, D0, G0, 0, 0, 0, 0, 0, 'defeat', 0), 'c_equal': (.70, .70, D0, G0, 0, 0, 0, 0, 0, 'unconfirmed', 0),
         'd_gating_Dpeak_over96': (.80, .60, D0, G0, 11e6, 11e6, 0, 0, 0, 'unconfirmed (memory)', 0), 'e_gating_Gpeak_low': (.80, .60, D0, G0, 0, -6e6, 0, 0, 0, 'unconfirmed (memory)', 0),
         'f_missing_seed': (.80, .60, D0, G0, 0, 0, 10, 0, 0, 'incomplete', 5), 'g_small_gap': (.705, .70, D0, G0, 0, 0, 0, 0, 0, 'unconfirmed', 0), 'h_known20': (.80, .60, D0, G0, 0, 0, 0, 0, 0, 'accept', 0),
         'i_ledger_fails_gating_ok': (.80, .60, Dled, 'K3 JG20 32004192', 0, 0, 0, 0, 0, 'accept', 0), 'j_G_arm_missing': (.80, .60, D0, G0, 0, 0, 0, 0, 1, None, 4), 'k_G_partial_items': (.80, .60, D0, G0, 0, 0, 0, 10, 0, 'incomplete', 5)}
res = {}
for c, (pd, pg, da, ga, dD, dG, ds, di, gm, exp, expx) in cases.items():
    fd, fg = f'{out}/D_{c}.jsonl', f'{out}/G_{c}.jsonl'; rows(fd, pd); rows(fg, pg, ds, di); fa = arena(c, dD, dG)
    scp(fd, f'gs02-gs15:{X}/{rd}/D_{c}.jsonl'); scp(fa, f'gs02-gs15:{X}/{rd}/arena_{c}.json')
    if gm: ssh(f"docker exec aqrl_main rm -f {X}/{rd}/G_{c}.jsonl")
    else: scp(fg, f'gs02-gs15:{X}/{rd}/G_{c}.jsonl')
    ssh(f"docker exec aqrl_main rm -rf {X}/{rd}/out_{c}")
    env = dict(os.environ, FIN_MODE='case', FIN_ITEMS='items/e137_math240.json', FIN_D=f'{rd}/D_{c}.jsonl', FIN_G=f'{rd}/G_{c}.jsonl', FIN_DARGS=da, FIN_GARGS=ga, FIN_NSEEDS='4', FIN_ARENA=f'{X}/{rd}/arena_{c}.json', FIN_OUT=f'{X}/{rd}/out_{c}', FIN_LOCAL=f'{out}/fin_{c}')
    r = subprocess.run(['bash', f'{P}/code/finalize.sh'], env=env, capture_output=True, text=True)
    vf = f'{out}/fin_{c}/verdict_record.json'; v = json.load(open(vf)) if os.path.exists(vf) else None
    res[c] = dict(expected=exp, expected_exit=expx, actual=v['verdict'] if v else None, exit=r.returncode, diff=round(v['mean_diff_pt'], 2) if v else None, lo=round(v['lower95_onesided'], 2) if v else None, hi=round(v['upper95_onesided'], 2) if v else None,
                  gatingD=round(v['gating_peak_D_MB'], 1) if v else None, gatingG=round(v['gating_peak_G_MB'], 1) if v else None, ledgerD=round(v['ledger_peak_D_MB'], 1) if v else None, n_items=v['n_items'] if v else None,
                  pass_=(exp == (v['verdict'] if v else None)) and r.returncode == expx, stderr_tail=r.stderr[-200:] if (r.returncode and not v) else '')
res['h_known20']['known_answer_ok'] = abs(res['h_known20']['diff'] - 20) < 3 * 1.2 + 1
res['all_pass'] = all(v['pass_'] for k, v in res.items() if k != 'all_pass') and res['h_known20']['known_answer_ok']
json.dump(res, open(f'{out}/decision_cases.json', 'w'), indent=1); print(json.dumps(res, indent=1))
