"""E-0137 decision cases through finalize.sh (the production verdict path), run from the rloop root on the login node. usage: python experiments/E-0137/code/decision_cases.py <local outdir> <gs15 dir under E-0132 (default cases137)>
Synthetic pu rows on the 240 frozen items x 4 seeds (n_in 100, n_gen 8000, no cap hits) are pushed to gs15; finalize.sh (FIN_MODE=case) runs analyze137.py with the measured arena file (results/smoke/arena.json, gating) and the ledger args.
Cases (expected verdict): a D>G clear -> accept; b D<G clear -> defeat; c equal -> unconfirmed; d gating D peak > 96 (arena +11 MB both arms, ledger args unchanged) -> unconfirmed (memory);
e gating G peak < D - 3 (G arena -6 MB, ledger unchanged) -> unconfirmed (memory); f a G seed missing for 10 items -> incomplete (exit 5); g D>G but lower bound <= 0 -> unconfirmed; h known answer p .80 vs .60 -> accept, diff within 3 SE of +20;
i ledger args fail (D state +12 MB) but gating passes -> accept (the ledger is report-only); j whole G arm missing -> finalize exit 4, no verdict; k G arm partial (one of four files... 10 items drop all seeds) -> incomplete;
l-p arena gate (+ q-u launch_3 issue 2: zero slope with flags intact, stored arena != components, consistent zero slope, components missing, slope 2x) (launch_2 issue 2): l plan sha256 != frozen, m resident check missing, m2 resident check failed, n calibration 1024 tokens, p KV slope check failed -> analyze137.py refuses (exit 4 from finalize.sh, no verdict file);
exec_5 (launch_4): c0 identical paired scores on the 240 x 4 memory-qualified fixture -> defeat with upper bound EXACTLY 0 (and lower 0); v seed 3 replaced by seed 7 (10 items), w no complete pair at all (D seeds 10-13), x a repeated (item, seed) cell -> incomplete (exit 5; w: record written before any bootstrap);
y / y2 NaN stored in the arena (arena bytes / KV endpoint) and z-z3 PW queue record wrong shape / dtype / missing / bytes -> analyzer refuses (exit 4, no verdict); every case also runs scripts/score.py on its result folder and records its expected (verdict none, "no predictions block") and actual output; a (accept) and c0 also assert the G93 comparator label in verdict_record.json.
o0-o3 (+ o4/o5 stale-marker cases, launch_3 issue 3) FULL mode (launch_2 issue 3) on synthetic 8-file rows in gs15 E-0132/cases137full: o0 all ok -> exit 0 + finalize.done; o1 raw-row copy fails, o2 outputs generator fails, o3 outputs copy fails -> exit 10 / 11 / 12 and NO finalize.done."""
import json, sys, os, subprocess, shutil, numpy as np
P = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137'; CF = '/login2-data/leesangjun/.ssh/origin.conf'; out = sys.argv[1]; rd = sys.argv[2] if len(sys.argv) > 2 else 'cases137'
X = '/SSD/actquant_rloop/E-0132'; os.makedirs(out, exist_ok=True)
items = json.load(open(f'{P}/results/items/e137_math240.json')); rng = np.random.default_rng(5)
ssh = lambda c: subprocess.run(['ssh', '-n', '-F', CF, 'gs02-gs15', c], check=True)
scp = lambda a, b: subprocess.run(['scp', '-q', '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-F', CF, a, b], check=True)
ssh(f'mkdir -p {X}/{rd}')
SAME = {(x['id'], k): float(rng.random() < .7) for x in items for k in range(4)}   # c0: one value matrix written to BOTH arms
def rows(f, p, drop_seed=0, drop_items=0, mode=''):
    with open(f, 'w') as fo:
        for n, x in enumerate(items):
            for k in range(4):
                if drop_seed and n < drop_seed and k == 3: continue
                if drop_items and n < drop_items: continue
                kk = 7 if (mode == 'seed7' and n < 10 and k == 3) else (10 + k if mode == 'allnew' else k)
                v = SAME[(x['id'], k)] if mode == 'same' else float(rng.random() < p)
                fo.write(json.dumps(dict(id=x['id'], k=kk, value=v, hit_cap=False, n_in=100, n_gen=8000)) + '\n')
                if mode == 'dup' and n < 10 and k == 3: fo.write(json.dumps(dict(id=x['id'], k=kk, value=v, hit_cap=False, n_in=100, n_gen=8000)) + '\n')
base = json.load(open(f'{P}/results/smoke/arena.json'))
MUT = {'l_plan_sha_mismatch': lambda a: a['D93'].__setitem__('plan_sha256', '0' * 64), 'm_resident_check_missing': lambda a: a['G93'].pop('resident_check_pass'),
       'm2_resident_check_failed': lambda a: (a['D93'].__setitem__('resident_check_pass', False), a['D93']['resident'].__setitem__('pass', False)), 'n_calib_1024': lambda a: a['D93'].__setitem__('calib_tokens', 1024),
       'q_zero_slope_stored_flag_ok': lambda a: a['D93'].__setitem__('kv_bytes_per_token', 0.0), 'r_arena_stored_mismatch': lambda a: a['G93'].__setitem__('arena_bytes_2048', 46000000.0),
       's_zero_slope_consistent': lambda a: (a['D93']['components'].__setitem__('kv_bytes_at_16384', a['D93']['components']['kv_bytes_at_2048']), a['D93'].__setitem__('kv_bytes_per_token', 0.0)),
       't_components_missing': lambda a: a['G93'].pop('components'), 'u_slope_double': lambda a: (a['G93']['components'].__setitem__('kv_bytes_at_16384', 2 * a['G93']['components']['kv_bytes_at_16384'] - a['G93']['components']['kv_bytes_at_2048']), a['G93'].__setitem__('kv_bytes_per_token', 2 * 6656.0)),
       'p_kv_slope_fail': lambda a: a['G93'].__setitem__('kv_slope_linear_check', False),
       'y_nan_arena_stored': lambda a: a['D93'].__setitem__('arena_bytes_2048', float('nan')), 'y2_nan_kv_endpoint': lambda a: a['G93']['components'].__setitem__('kv_bytes_at_16384', float('nan')),
       'z_pwq_shape': lambda a: a['D93']['pw_queue']['layers'][3]['qp'].__setitem__('shape', [32, 8, 31, 128]), 'z2_pwq_dtype': lambda a: a['G93']['pw_queue']['layers'][0]['qps'].__setitem__('dtype', 'torch.float16'),
       'z3_pwq_missing': lambda a: a['D93'].pop('pw_queue'), 'z4_pwq_bytes': lambda a: a['G93']['pw_queue']['layers'][5]['qv'].__setitem__('bytes', 1)}
def arena(c, dD=0, dG=0):
    a = json.loads(json.dumps(base)); a['D93']['resident']['pw_queue'] = a['D93'].get('pw_queue'); a['G93']['resident']['pw_queue'] = a['G93'].get('pw_queue'); a['D93']['arena_bytes_2048'] += dD; a['G93']['arena_bytes_2048'] += dG; a['D93']['components']['slice_alloc_per_row'] += dD; a['G93']['components']['slice_alloc_per_row'] += dG; MUT[c](a) if c in MUT else None; f = f'{out}/arena_{c}.json'; json.dump(a, open(f, 'w')); return f
D0 = 'K3 DK93 20004192'; G0 = 'K3 JG20 19998304'; Dled = 'K3 DK93 32004192'
# case: (pD, pG, dargs, gargs, dD, dG, drop_seed, drop_items, g_missing, expected verdict, expected exit)
CASE_MODE = {'c0_identical_pairs_defeat_upper0': 'same', 'v_seed_replaced': 'seed7', 'w_no_complete_pairs': 'allnew', 'x_duplicate_cell': 'dup'}
cases = {'a_accept': (.75, .65, D0, G0, 0, 0, 0, 0, 0, 'accept', 0), 'b_defeat': (.60, .75, D0, G0, 0, 0, 0, 0, 0, 'defeat', 0), 'c_equal': (.70, .70, D0, G0, 0, 0, 0, 0, 0, 'unconfirmed', 0),
         'd_gating_Dpeak_over96': (.80, .60, D0, G0, 11e6, 11e6, 0, 0, 0, 'unconfirmed (memory)', 0), 'e_gating_Gpeak_low': (.80, .60, D0, G0, 0, -6e6, 0, 0, 0, 'unconfirmed (memory)', 0),
         'f_missing_seed': (.80, .60, D0, G0, 0, 0, 10, 0, 0, 'incomplete', 5), 'g_small_gap': (.705, .70, D0, G0, 0, 0, 0, 0, 0, 'unconfirmed', 0), 'h_known20': (.80, .60, D0, G0, 0, 0, 0, 0, 0, 'accept', 0),
         'c0_identical_pairs_defeat_upper0': (.70, .70, D0, G0, 0, 0, 0, 0, 0, 'defeat', 0), 'v_seed_replaced': (.80, .60, D0, G0, 0, 0, 0, 0, 0, 'incomplete', 5), 'w_no_complete_pairs': (.80, .60, D0, G0, 0, 0, 0, 0, 0, 'incomplete', 5), 'x_duplicate_cell': (.80, .60, D0, G0, 0, 0, 0, 0, 0, 'incomplete', 5),
         'i_ledger_fails_gating_ok': (.80, .60, Dled, 'K3 JG20 32004192', 0, 0, 0, 0, 0, 'accept', 0), 'j_G_arm_missing': (.80, .60, D0, G0, 0, 0, 0, 0, 1, None, 4), 'k_G_partial_items': (.80, .60, D0, G0, 0, 0, 0, 10, 0, 'incomplete', 5)}
for c in MUT: cases[c] = (.80, .60, D0, G0, 0, 0, 0, 0, 0, None, 4)
R = lambda v, k, n=2: round(v[k], n) if (v and v.get(k) is not None) else None
res = {}
for c, (pd, pg, da, ga, dD, dG, ds, di, gm, exp, expx) in cases.items():
    fd, fg = f'{out}/D_{c}.jsonl', f'{out}/G_{c}.jsonl'; cm = CASE_MODE.get(c, ''); rows(fd, pd, mode=cm); rows(fg, pg, ds, di, mode=('same' if cm == 'same' else '')); fa = arena(c, dD, dG)
    scp(fd, f'gs02-gs15:{X}/{rd}/D_{c}.jsonl'); scp(fa, f'gs02-gs15:{X}/{rd}/arena_{c}.json')
    if gm: ssh(f"docker exec aqrl_main rm -f {X}/{rd}/G_{c}.jsonl")
    else: scp(fg, f'gs02-gs15:{X}/{rd}/G_{c}.jsonl')
    ssh(f"docker exec aqrl_main rm -rf {X}/{rd}/out_{c}")
    shutil.rmtree(f'{out}/fin_{c}', ignore_errors=True)
    env = dict(os.environ, FIN_MODE='case', FIN_ITEMS='items/e137_math240.json', FIN_D=f'{rd}/D_{c}.jsonl', FIN_G=f'{rd}/G_{c}.jsonl', FIN_DARGS=da, FIN_GARGS=ga, FIN_NSEEDS='4', FIN_ARENA=f'{X}/{rd}/arena_{c}.json', FIN_OUT=f'{X}/{rd}/out_{c}', FIN_LOCAL=f'{out}/fin_{c}')
    r = subprocess.run(['bash', f'{P}/code/finalize.sh'], env=env, capture_output=True, text=True)
    vf = f'{out}/fin_{c}/verdict_record.json'; v = json.load(open(vf)) if os.path.exists(vf) else None
    lab = "E-0136 GGA+PW G20 local extension (341 fp16 pivots; beyond the paper's budget range)"; label_ok = (v['comparator']['G93']['label'] == lab and v['comparator']['G93']['ledger_state_bytes_arg'] == int(ga.split()[2]) and v['comparator']['G93']['plan_sha256'].startswith('8bfdfe8b')) if (v and v.get('comparator')) else None
    sp = subprocess.run(['python3', 'scripts/score.py', 'experiments/E-0137', '--results', os.path.relpath(f'{out}/fin_{c}', P)], cwd=os.path.dirname(os.path.dirname(P)), capture_output=True, text=True) if (v and os.path.exists(f'{out}/fin_{c}/per_unit.jsonl') and os.path.getsize(f'{out}/fin_{c}/per_unit.jsonl')) else None
    try: sj = json.loads(sp.stdout) if sp else None
    except ValueError: sj = {'verdict': 'unparsable'}
    score_py = dict(expected_verdict='none', expected_problem='no predictions block', actual_verdict=sj.get('verdict') if sj else None, actual_problems=sj.get('problems') if sj else None, rc=sp.returncode if sp else None, ran=bool(sp), note=None if sp else 'not run: no per_unit.jsonl (analyzer refused / no pairs / arm missing)')
    score_ok = (not sp) or (sj.get('verdict') == 'none' and any('no ```predictions block' in x for x in sj.get('problems', [])))
    res[c] = dict(expected=exp, expected_exit=expx, score_py=score_py, comparator_label_ok=label_ok, actual=v['verdict'] if v else None, exit=r.returncode, diff=R(v, 'mean_diff_pt'), lo=R(v, 'lower95_onesided'), hi=R(v, 'upper95_onesided'),
                  gatingD=R(v, 'gating_peak_D_MB', 1), gatingG=R(v, 'gating_peak_G_MB', 1), ledgerD=R(v, 'ledger_peak_D_MB', 1), n_items=v['n_items'] if v else None,
                  pass_=(exp == (v['verdict'] if v else None)) and r.returncode == expx and bool(score_ok) and (label_ok is not False) and (c not in ('a_accept', 'c0_identical_pairs_defeat_upper0') or label_ok is True) and (c != 'c0_identical_pairs_defeat_upper0' or (v['upper95_onesided'] == 0.0 and v['lower95_onesided'] == 0.0 and v['n_items'] == 240 and v['memory_qualifies'] is True)) and (c != 'w_no_complete_pairs' or (v is not None and v['n_items'] == 0)), stderr_tail=r.stderr[-200:] if (r.returncode and not v) else '')

# ---- full-mode cases (o0-o3): 8 synthetic pu/pm files named like the real run, jobs file, arena; FIN_ACC / FIN_E / FIN_RES redirect finalize.sh's full branch to them ----
FA = 'cases137full'; FE = f'{X}/{FA}_e'; FD = f'{out}/full_src'; os.makedirs(FD, exist_ok=True)
half = {h: {x['id'] for x in json.load(open(f'{P}/results/items/e137_math240_{h}.json'))} for h in 'ab'}
ssh(f'docker exec aqrl_main rm -rf {X}/{FA} {FE}'); ssh(f'mkdir -p {X}/{FA} {FE}')
for t, p in (('D93', .75), ('G93', .65)):
    for sd, ks in (('s01', (0, 1)), ('s23', (2, 3))):
        for h in 'ab':
            fu, fp = f'{FD}/pu_{t}{sd}{h}.jsonl', f'{FD}/{t}{sd}{h}_pm.jsonl'
            with open(fu, 'w') as a_, open(fp, 'w') as b_:
                for x in items:
                    if x['id'] not in half[h]: continue
                    for k in ks:
                        v = float(rng.random() < p); a_.write(json.dumps(dict(id=x['id'], k=k, value=v, hit_cap=False, n_in=100, n_gen=8000)) + '\n')
                        b_.write(json.dumps(dict(id=x['id'], k=k, arm=t, n_in=100, n_gen=8000, hit_cap=False, finish='stop', text='synthetic ' * 50, gold='1')) + '\n')
            scp(fu, f'gs02-gs15:{X}/{FA}/pu_{t}{sd}{h}.jsonl'); scp(fp, f'gs02-gs15:{X}/{FA}/{t}{sd}{h}_pm.jsonl')
open(f'{FD}/jobs137_gs15.jsonl', 'w').write('{"run_id": "synthetic", "event": "end"}\n'); scp(f'{FD}/jobs137_gs15.jsonl', f'gs02-gs15:{FE}/jobs137_gs15.jsonl')
for c, ff, expx in (('o0_full_ok', '', 0), ('o1_rawrow_copy_fails', 'copy', 10), ('o2_outputs_gen_fails', 'gen', 11), ('o3_outputs_copy_fails', 'outcopy', 12)):
    rd_ = f'{out}/fin_{c}'; shutil.rmtree(rd_, ignore_errors=True); ssh(f'docker exec aqrl_main rm -rf {FE}/final {FE}/outputs.jsonl {FE}/arena.json')
    env = dict(os.environ, FIN_MODE='full', FIN_ACC=FA, FIN_E=FE, FIN_RES=rd_, FIN_FORCE_FAIL=ff, FIN_ARENA_SRC=f'{P}/results/smoke/arena.json')
    r = subprocess.run(['bash', f'{P}/code/finalize.sh'], env=env, capture_output=True, text=True); done = os.path.exists(f'{rd_}/finalize.done')
    res[c] = dict(expected=None, expected_exit=expx, actual=None, exit=r.returncode, finalize_done_exists=done, expected_finalize_done=(expx == 0), outputs_exists=os.path.exists(f'{rd_}/outputs.jsonl'),
                  verdict=(json.load(open(f'{rd_}/verdict_record.json'))['verdict'] if os.path.exists(f'{rd_}/verdict_record.json') else None), pass_=(r.returncode == expx and done == (expx == 0)), stderr_tail=(r.stdout + r.stderr)[-200:])
# launch_3 issue 3: a previous finalize.done is present and a step fails early -> no marker afterwards (o4 arena upload fails, exit 6; o5 input file missing, exit 4)
for c, kw, expx in (('o4_stale_marker_arena_upload_fails', dict(FIN_ARENA_SRC=f'{out}/NO_SUCH_ARENA.json'), 6), ('o5_stale_marker_input_missing', dict(FIN_ACC='cases137full_nodir'), 4)):
    rd_ = f'{out}/fin_{c}'; shutil.rmtree(rd_, ignore_errors=True); os.makedirs(rd_); open(f'{rd_}/finalize.done', 'w').write('STALE from an earlier run\n'); ssh(f'docker exec aqrl_main rm -rf {FE}/final {FE}/outputs.jsonl {FE}/arena.json')
    env = dict(os.environ, FIN_MODE='full', FIN_ACC=FA, FIN_E=FE, FIN_RES=rd_, FIN_ARENA_SRC=f'{P}/results/smoke/arena.json'); env.update(kw)
    r = subprocess.run(['bash', f'{P}/code/finalize.sh'], env=env, capture_output=True, text=True); done = os.path.exists(f'{rd_}/finalize.done')
    res[c] = dict(expected=None, expected_exit=expx, actual=None, exit=r.returncode, finalize_done_exists=done, expected_finalize_done=False, stale_marker_present_before=True, pass_=(r.returncode == expx and not done), stderr_tail=(r.stdout + r.stderr)[-200:])
res['h_known20']['known_answer_ok'] = abs(res['h_known20']['diff'] - 20) < 3 * 1.2 + 1
res['all_pass'] = all(v['pass_'] for k, v in res.items() if k != 'all_pass') and res['h_known20']['known_answer_ok']
json.dump(res, open(f'{out}/decision_cases.json', 'w'), indent=1); print(json.dumps(res, indent=1))
