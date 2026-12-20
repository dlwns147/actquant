"""E-0175 p1: write results/lock/LOCK175.json (run inside the tf5 container / aqrl_main after qualification passed, before any verdict row exists): hashes of plan, manifests, code, queue; analysis spec."""
import json, hashlib, os, time, subprocess
X = '/SSD/actquant_rloop/E-0180'; sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {f'code/{f}': sh(f'{X}/code/{f}') for f in ['dithlib170.py', 'd170.py', 'patch170.py', 'patch175.py', 'run170.py', 'serve170.sh', 'env170e.sh', 'env170_weyl.sh', 'env170_sr.sh', 'queue_score170.sh', 'mkqueue175.py', 'analysis175.py', 'collect175.py', 'ktest170.py', 'test170.py', 'ledger170.py', 'dith175.py', 'test_dith_kernel170.py']}
for f in ['eng/e126/gdn126s.py', 'eng/code/w3/gdn126s.py', 'eng/e126/engine98y.py']: code[f] = sh(f'{X}/{f}')
for f in ['run169.py', 'chunk169.py', 'ref169base.py']: code['p1/' + f] = sh(f'{X}/p1/{f}') if os.path.exists(f'{X}/p1/{f}') else sh(f'/SSD/actquant_rloop/E-0169/p1/{f}')
code['E-0169/p3/score169.py'] = sh('/SSD/actquant_rloop/E-0169/p3/score169.py')
man = {k: sh(f'/SSD/actquant_rloop/E-0169/p3/items_final/{k}_MANIFEST169.json') for k in ('MATH', 'ZEBRA')}
exp = json.load(open('/SSD/actquant_rloop/E-0169/p3/lock/manifests169.json')); assert man['MATH'] == exp['math']['sha256'] and man['ZEBRA'] == exp['zebra']['sha256'], 'manifest changed'
blocks = {n: sh(f'/SSD/actquant_rloop/E-0169/p4/queue/{n}.json') for n in ('MATH_b0', 'MATH_b1')}
q = f'{X}/p3/queue/queue_score175.txt'
L = dict(experiment='E-0175', call='p1', written=time.strftime('%Y-%m-%dT%H:%M:%S'), verdict_rows_opened=False,
    arms=dict(weyl='E170_DM=5: arXiv 2609.39185 golden-ratio Weyl dither as published: u = {o_{r,c} + t alpha}, alpha = phi - 1, o = {0.7548776662 (r+1) + 0.5698402910 (c+1) + 0.1234567 l} (sigma = 0), 32-bit accumulator, top 24 bits; encode k = clamp(floor((y+3)/2 + u), 0, 3), z = 2k - 3; decode x = s z (nothing subtracted)',
              sr='E170_DM=6: plain stochastic rounding, iid u from the counter hash (E-0170 iid hash of seed, t, layer, head, i, j), same encode, plain decode',
              references='nearest and quad rows of E-0173 (HX1017, same items / seeds / GPU type); never re-scored here'),
    plan_HX1017=dict(path='/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt', sha256=sh('/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'), ledger_bytes_brief=6997856),
    manifests=dict(sha256=man, path='/SSD/actquant_rloop/E-0169/p3/items_final', p4_blocks_sha256=blocks, note='unchanged; same blocks as E-0173'),
    code_sha256=code, engine='chunk path E126_BP=0 E169_CHUNK=128, K3 g128 KV, W4, reference codec E168_QUOT=1 E163_RC0=1 E168_REFFIT=1, E126_S=1 auto159 auto_max, E98T_MARGIN=4, MF 512',
    seeds=[162001, 162002], cap=16384, tasks=['math (930)', 'zebra (546)'], ruler='not run (user G-99)',
    queue=dict(file=q, sha256=sh(q), lines=12),
    analysis=dict(file='code/analysis175.py', sha256=code['code/analysis175.py'], statistics='paired by item, clustered over both seeds, B = 4000, seed 175, 95 % percentile; contrasts weyl-quad, weyl-nearest, sr-quad, sr-nearest, weyl-sr per task; capped share',
                  flags='weyl_below_quad = MATH 95 % upper bound of weyl - quad < 0; weyl_at_least_quad = lower bound > -2.5 pp; weyl_beats_quad = lower bound > 0 (margin 2.5 pp as E-0173); same for sr; no Zebra / RULER gate needed for a published-method arm, Zebra reported'),
    stop_rules='state ledger != 6,997,856 B (HX1017) or switch-off sha != c8bd92c0 -> report, launch nothing')
os.makedirs(f'{X}/results/lock', exist_ok=True); json.dump(L, open(f'{X}/results/lock/LOCK175.json', 'w'), indent=1); print('LOCK175 written', L['queue'])
