"""E-0185 v2 CPU test of the spec builders and the scorers on SYNTHETIC outputs (no model). usage: test_specs185.py WORKDIR"""
import sys, os, json, subprocess, random, glob
import numpy as np
W = sys.argv[1]; C = os.path.dirname(os.path.abspath(__file__)); os.makedirs(W, exist_ok=True)
TE, IM = 248069, 248046; ok = []


def sh(*a): subprocess.run([sys.executable, *a], check=True)


def check(n, c, info=''): ok.append(bool(c)); print(('PASS ' if c else 'FAIL ') + n, info, flush=True)


def spec_rows(S, tag): return [r for f in sorted(glob.glob(f'{S}/{tag}_[0-9]*.json')) for r in json.load(open(f))['rows']]


S = f'{W}/specs'; O = f'{W}/out'; os.makedirs(O, exist_ok=True); rnd = random.Random(0)
for cmd in ('exp2a', 'gates', 'e0gen', 'x4'): sh(f'{C}/mkspecs185.py', cmd, S)
x2a = spec_rows(S, 'x2a')
check('exp2a 800 rows, 4 arms x 200 items', len(x2a) == 800 and len({r['meta']['hid'] for r in x2a}) == 200)
check('exp2a seeds common per item', all(len({r['seed'] for r in x2a if r['meta']['hid'] == h}) == 1 for h in {r['meta']['hid'] for r in x2a}))
J = '11,12,14'; je = [r for r in x2a if r['meta']['arm'] == 'JE'][0]; check('JE action', je['actions'] == [f'stopq@{J}'] and je['t_b'] == 1)
oe = [r for r in x2a if r['meta']['arm'] == 'OE'][0]; OUTL = oe['actions'][0].split('@')[1]
check('OE = the other 21 layers', len(OUTL.split(',')) == 21 and '11' not in OUTL.split(','))
# gates
g0q = spec_rows(S, 'g0q'); gq = {r['meta']['arm']: r for r in g0q if r['group'] == g0q[0]['group']}
check('g0q rows: mode-1 qperturb / qdinit at t=64, DCH arm G, klref DIRECT',
      gq['DIRECT']['sched'] == [[64, [gq['DIRECT']['sched'][0][1][0]]]] and gq['DIRECT']['sched'][0][1][0].startswith('qperturb:') and gq['DCH']['sched'][0][1][0].startswith('qdinit:')
      and gq['DCH']['arm']['kind'] == 'G' and gq['DCH']['klref'] == gq['DIRECT']['rid'] and gq['BASE']['klref'] == gq['DIRECT']['rid'] and not any('stopq' in str(r['sched']) for r in gq.values()), str(len(g0q)))
gph = spec_rows(S, 'gparh'); check('gparh null arm on all rows', len(gph) == 16 and all(r['arm']['kind'] == 'G' and r['arm']['nw'] == 0 for r in gph))
# Exp 0
e0 = spec_rows(S, 'e0gen'); main_items = {r['meta']['item'] for r in x2a}
check('e0gen 16 rows on calibration items (12 math + 4 struct), 1536 tokens, no probe', len(e0) == 16 and all(r['n_end'] == 1536 and 'probe' not in r for r in e0)
      and sum(r['meta']['task'] == 'struct' for r in e0) == 4 and not ({r['meta']['item'] for r in e0} & main_items))
with open(f'{O}/e0gen_00.jsonl', 'w') as fo:
    for r in e0: fo.write(json.dumps(dict(rid=r['rid'], prompt_ids=r['prompt_ids'], gen=[rnd.randrange(100, 5000) for _ in range(1536)], seed=r['seed'], meta=r['meta'], stopped=False)) + '\n')
sh(f'{C}/mkspecs185.py', 'e0probe', S, O, f'{W}/sens')
sp = json.load(open(glob.glob(f'{S}/e0probe_00.json')[0])); pr = sp['rows']
check('e0probe forced along e0gen histories, probe, sens map per row', len(pr) == 16 and all(r['after'] == 'forced' and r['probe'] == 1 and r['n_end'] == 1536 and len(r['hist']) == 1536 for r in pr)
      and set(sp['sens']) == {r['rid'] for r in pr} and sp['sens_n0'] == 128 and all(sp['sens'][r['rid']].endswith(f"sens_{r['meta']['src']}.npz") for r in pr))
# x4
x4h, x4b = spec_rows(S, 'x4h'), spec_rows(S, 'x4b')
check('x4h = 120 batch-d items x (HXR0, EE), plan HX1017', len(x4h) == 240 and json.load(open(f'{S}/x4h_00.json'))['plan'] == 'HX1017' and all(r['meta']['item'].startswith('st182d') for r in x4h))
check('x4b = 120 d + 40 c struct, plan B2T, seeds = Phase A seeds for c', len(x4b) == 160 and json.load(open(f'{S}/x4b_00.json'))['plan'] == 'B2T'
      and all(r['seed'] == next(z['seed'] for z in x2a if z['meta']['hid'] == r['meta']['hid']) for r in x4b if r['meta']['hid'].startswith('c')))
# fake Phase A + x4b outputs
def fake(f, kind):
    with open(f'{O}/{os.path.basename(f)[:-5]}.jsonl', 'w') as fo:
        base = {}
        for r in json.load(open(f))['rows']:
            h = r['meta']['hid']; b = base.setdefault(h, [rnd.randrange(100, 5000) for _ in range(3000)])
            arm = r['meta']['arm']; nd = rnd.randrange(3, 50)
            g = list(b) if arm in ('QQ', 'EE', 'B2TR0', 'HXR0') else b[:nd] + [b[nd] + 1] + [rnd.randrange(100, 5000) for _ in range(2000)]
            stop = rnd.random() < 0.5
            if arm in ('QQ', 'B2TR0'):
                if stop: te = rnd.randrange(1500, 2500); g = g[:te] + [TE] + g[te + 1:te + rnd.choice([20, 600])] + [IM]
                else: g = g[:2048]
            elif stop: g = g + [IM]
            fo.write(json.dumps(dict(rid=r['rid'], group=r['group'], prompt_ids=r['prompt_ids'], gen=g, stopped=stop, seed=r['seed'], meta=r['meta'], st=[], stat_from=0)) + '\n')
for f in sorted(glob.glob(f'{S}/x2a_[0-9]*.json')): fake(f, 'a')
for f in sorted(glob.glob(f'{S}/x4[hb]_[0-9]*.json')): fake(f, 'b')
sh(f'{C}/mkspecs185.py', 'exp1', S, O, O)
sel = json.load(open(f'{S}/x1_selection.json')); check('exp1 selection T <= 40 (Phase A, c items), A <= 32 (x4b B2T)', 0 < len(sel['T']) <= 40 and 0 < len(sel['A']) <= 32
      and all(h.startswith('c') for h in sel['T']), f"T {len(sel['T'])} A {len(sel['A'])} A_loss {sel['n_A_loss']}")
rec = spec_rows(S, 'x1recT'); recA = spec_rows(S, 'x1recA')
check('record rows: forced R0 with record = t_b - 64, n_end = t_b + W + 65', all(r['record'] == r['t_b'] - 64 and r['after'] == 'forced' and r['n_end'] == r['t_b'] + r['meta']['W'] + 65 for r in rec + recA))
fT = spec_rows(S, 'x1Tf'); fA = spec_rows(S, 'x1Af')
nT = len({r['meta']['hid'] for r in fT}); check('forced T: 32 arms per history (incl. FLOOR, 6 fold arms), W = 256', len(fT) == 32 * nT and all(r['meta']['W'] == 256 for r in fT), f'{len(fT)} / {nT}')
rj = {r['meta']['hid']: (os.path.basename(f)[:-5], r['rid']) for f in glob.glob(f'{S}/x1rec[TA]_[0-9]*.json') for r in json.load(open(f))['rows']}
xs = [r for r in fT + fA if r.get('arm') and r['arm']['kind'] in ('X', 'Xw')]
check('X / Xw arms point at their history record file', len(xs) > 0 and all(r['arm']['fut'] == f"/SSD/actquant_rloop/E-0185/out/{rj[r['meta']['hid']][0]}.jsonl.rec_{rj[r['meta']['hid']][1]}.npz" for r in xs))
check('forced klref EX (FLOOR -> R0), n_end = t_b + W + 1', all((r['klref'] is None) == (r['meta']['arm'] == 'EX') and (r['meta']['arm'] != 'FLOOR' or r['klref'].endswith('f_R0')) and r['n_end'] == r['t_b'] + r['meta']['W'] + 1 for r in fT + fA))
check('forced A window W in [32, 256] and history covers W + 65', all(32 <= r['meta']['W'] <= 256 and len(r['hist']) >= r['t_b'] + r['meta']['W'] + 65 for r in fA))
frT = spec_rows(S, 'x1T'); frA = spec_rows(S, 'x1A')
check('free arms: 8 per history, to the 16,384 cap', len(frT) == 8 * len(sel['T']) and len(frA) == 8 * len(sel['A']) and all(r['n_end'] == 16384 for r in frT + frA))
check('A jobs plan B2T, T jobs HX1017', all(json.load(open(f))['plan'] == 'B2T' for f in glob.glob(f'{S}/x1A*_[0-9]*.json') + glob.glob(f'{S}/x1recA_[0-9]*.json'))
      and all(json.load(open(f))['plan'] == 'HX1017' for f in glob.glob(f'{S}/x1T*_[0-9]*.json')))
if frA: r = frA[0]; check('answer window t_b = te + 1 (reads </think> first)', r['hist'][r['t_b'] - 1] == TE, str(r['t_b']))
r0 = [r for r in fT if r['meta']['arm'] == 'X_G2_W'][0]
check('X_G2_W cfg (common target, fut)', r0['arm'].get('common') is True and r0['arm']['kind'] == 'X' and r0['arm']['layers'] == [10, 11, 12, 13, 14] and r0['arm']['nw'] == 256 and r0['arm']['t0'] == 1024)
check('exp1 jobs <= 258 rows', all(len(json.load(open(f))['rows']) <= 258 for f in glob.glob(f'{S}/x1*_[0-9]*.json')))
# exp2b gating
json.dump(dict(all=dict(EE_minus_JE=dict(m=0.0, lo=-0.05, hi=0.05, n=200))), open(f'{W}/x2a_null.json', 'w'))
sh(f'{C}/mkspecs185.py', 'exp2b', S, O, f'{W}/x2a_null.json'); check('exp2b not built when Phase A EE-JE CI includes 0', not glob.glob(f'{S}/x2b_[0-9]*.json'))
json.dump(dict(all=dict(EE_minus_JE=dict(m=0.06, lo=0.01, hi=0.11, n=200))), open(f'{W}/x2a_pos.json', 'w'))
sh(f'{C}/mkspecs185.py', 'exp2b', S, O, f'{W}/x2a_pos.json')
x2b = spec_rows(S, 'x2b'); gb = {}
for r in x2b: gb.setdefault(r['group'], {})[r['meta']['arm']] = r
g = next(iter(gb.values())); n = g['SRC']['t_b']
check('exp2b 2x2: same pre-divergence prefix, token n* = EE / JE, precision via stopq', g['EEtokJE']['hist'][:n] == g['EEtokEE']['hist'][:n] == g['SRC']['hist']
      and g['EEtokJE']['hist'][n] == g['JEtokJE']['hist'][n] != g['EEtokEE']['hist'][n] == g['JEtokEE']['hist'][n] and g['JEtokEE']['sched'][0][1] == [f'stopq@{J}']
      and len(g['EEtokEE']['sched'][0][1][0].split('@')[1].split(',')) == 24 and g['EEtokEE']['t_b'] == n + 1)
check('exp2b inject sched', g['INJP']['sched'][1] == [n, [f"inject:{g['SRC']['rid']}:+1@{OUTL}"]] and g['INJM']['sched'][1][1][0].split(':')[2].startswith('-1'))
# fake outputs -> scorers
for pat in ('x1T_', 'x1A_', 'x1Tf_', 'x1Af_', 'x2b_'):
    for f in sorted(glob.glob(f'{S}/{pat}[0-9]*.json')):
        with open(f'{O}/{os.path.basename(f)[:-5]}.jsonl', 'w') as fo:
            for r in json.load(open(f))['rows']:
                gg = r['hist'] + ([TE] if rnd.random() < 0.4 else []) + [rnd.randrange(100, 5000) for _ in range(30)]
                sf = max(0, r['t_b'] - 16); st = [[0, 0, 0, 0, rnd.random() * 0.1] for _ in range(len(gg) - sf)]
                ast = dict(writes=10, target=8.0, rem=7.9, e2=128.0, avail=7.95, shortfall_heads=1, heads=320, read_rem=0.5 if r['meta']['arm'].startswith('X') else 0.06, read_e=1.0) if r.get('arm') else None
                fo.write(json.dumps(dict(rid=r['rid'], group=r['group'], gen=gg, stopped=rnd.random() < 0.5, seed=r['seed'], meta=r['meta'], st=st, stat_from=sf, arm_stats=ast)) + '\n')
for cmd in ('exp1', 'exp2a', 'exp2b'): sh(f'{C}/ana185.py', cmd, O, '--out', f'{W}/{cmd}.json')
sh(f'{C}/ana185.py', 'x4', O, '--phase', O, '--out', f'{W}/x4.json')
e1 = json.load(open(f'{W}/exp1.json'))
check('ana exp1 v2 decision keys', set(e1['decision']) == {'T', 'A'} and all(k in e1['decision']['T'] for k in ('G1_pass', 'F_adequate', 'mechanism_oracle', 'causal_adequate', 'behaviour')))
check('ana exp1 energy report (rem / attainable / target)', abs(e1['energy']['T']['X_W']['rem_over_target'] - 7.9 / 8) < 1e-6 and abs(e1['energy']['T']['X_W']['attainable_over_target'] - 7.95 / 8) < 1e-6)
check('ana exp1 energy gate + oracle capture recorded', e1['decision']['T']['energy_matched']['X_R'] and abs(e1['decision']['T']['oracle_capture']['X'] - 0.5) < 1e-9 and abs(e1['decision']['T']['equivalence_margin'] - 0.22) < 1e-9)
check('forced removal arms carry fut; all but F / Z carry common', all((r['arm'].get('fut') or r['arm']['kind'] == 'Z') and (r['arm'].get('common') is True) == (r['arm']['kind'] not in ('F', 'Z')) for r in fT + fA if r.get('arm')))
check('free arms carry neither fut nor common', all(not r['arm'].get('fut') and not r['arm'].get('common') for r in frT + frA if r.get('arm')))
check('ana exp1 random data -> not SUPPORTED', not e1['decision']['T']['mechanism_oracle'].startswith('SUPPORTED'), e1['decision']['T']['mechanism_oracle'])
e2b = json.load(open(f'{W}/exp2b.json')); check('ana exp2b 2x2 keys', 'token_toward' in e2b['disc'] and 'precision_toward' in e2b['disc'], e2b.get('reading', ''))
x4j = json.load(open(f'{W}/x4.json')); check('ana x4 deficit + headroom, n = 160', x4j['all']['n'] == 160 and 'headroom_EE_minus_HX' in x4j['all'], str(x4j['all']['n']))
# gates scorer on fake outputs (channel == direct up to 1e-4, control 1e-2)
for tag in ('gpar', 'gparh', 'g0', 'g0q'):
    for f in sorted(glob.glob(f'{S}/{tag}_[0-9]*.json')):
        outs = [f'{O}/{tag}_g_00.jsonl', f'{O}/{tag}_e_00.jsonl'] if tag == 'gpar' else [f'{O}/{tag}_e_00.jsonl'] if tag == 'gparh' else [f'{O}/{tag}_00.jsonl']
        for of in outs:
            with open(of, 'w') as fo:
                for r in json.load(open(f))['rows']:
                    gg = [7] * 96; arm = r['meta']['arm']; v = 1e-4 if arm in ('DIN', 'DCH') else 1e-2
                    fo.write(json.dumps(dict(rid=r['rid'], gen=gg, stat_from=0, st=[[0, 0, 0, 0, v]] * 96, meta=r['meta'])) + '\n')
sh(f'{C}/ana185.py', 'gates', O, '--out', f'{W}/gates.json'); gj = json.load(open(f'{W}/gates.json'))
check('ana gates: P, G0, G0q pass on synthetic channel == direct', gj['P_pass'] and gj['G0_pass'] and gj['G0q_pass'])
# exp0 ordering on a synthetic probe file: oracle = causal * noise, e2 unrelated -> causal_minus_e2 > 0
import torch
plan = {'plan': [[[2, 3, 4, 6, 8] * 6 + [2, 2]] for _ in range(24)]}; torch.save(plan, f'{W}/plan.pt')
nr, H, ns = 4, 32, 20; z = dict(ser_keys=np.array(['a']), probe_slots=np.arange(nr))
g_ = np.random.default_rng(1)
for j in range(24):
    e2 = g_.lognormal(0, 1, (ns, nr, H)); ca = g_.lognormal(0, 1, (ns, nr, H)); orc = ca * g_.lognormal(0, 0.2, (ns, nr, H))
    z.update({f'L{j}_or_n': np.arange(ns) * 16 + 64, f'L{j}_or_live': np.ones((ns, nr)), f'L{j}_or_e2': e2, f'L{j}_or_causal': ca, f'L{j}_or_oracle': orc,
              f'L{j}_or_oraclew': orc, f'L{j}_or_wcov': np.full((ns, nr), 64.0), f'L{j}_or_erow': g_.random((ns, nr, H, 128)), f'L{j}_omega': g_.random((H, 128)),
              f'L{j}_or_ev8': g_.random((ns, nr, H)), f'L{j}_or_cg0.01': g_.random((ns, nr, H)) + 1, f'L{j}_or_cg0.1': g_.random((ns, nr, H)) + 1})
np.savez(f'{W}/probe_syn.npz', **z)
sys.path.insert(0, C); import ana185
o_ = ana185.ordering([f'{W}/probe_syn.npz'], plan['plan'])
check('ana exp0 ordering: causal > e2 on synthetic oracle = causal x noise', o_['summary']['CAUSAL_CAPTURES'] and o_['A']['oracle']['rho_causal']['m'] > 0.8 and abs(o_['A']['oracle']['rho_e2']['m']) < 0.2,
      json.dumps(o_['summary']['rho_A_oracle']))
check('ana exp0 codec gain report', 'codec_gain' in o_ and len(o_['codec_gain']['heads']) == 24 * 32)
print(f'{sum(ok)}/{len(ok)} passed'); sys.exit(0 if all(ok) else 1)
