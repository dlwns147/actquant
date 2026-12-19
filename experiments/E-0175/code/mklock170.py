"""E-0170 p1: write results/lock/LOCK170.json (run inside aqrl_main on gs15 after the code is final; no verdict row exists).  Hashes: plan DB7, the E-0169 p3 manifests (unchanged, from the files), every code file of the arms, the queue, the analysis."""
import json, hashlib, os, sys, time
X = '/SSD/actquant_rloop/E-0175'; sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {}
for f in ['dithlib170.py', 'd170.py', 'patch170.py', 'run170.py', 'serve170.sh', 'env170e.sh', 'env170_quad.sh', 'env170_iid.sh', 'queue_score170.sh', 'mkqueue170.py', 'analysis170.py', 'collect170.py', 'ktest170.py', 'test170.py', 'ledger170.py', 'dith170.py']:
    code['code/' + f] = sh(f'{X}/code/{f}')
for f in ['eng/e126/gdn126s.py', 'eng/code/w3/gdn126s.py', 'eng/e126/engine98y.py']: code[f] = sh(f'{X}/{f}')
for f in ['run169.py', 'chunk169.py', 'ref169base.py']: code['p1/' + f] = sh(f'{X}/p1/{f}')
code['E-0169/p3/score169.py'] = sh('/SSD/actquant_rloop/E-0169/p3/score169.py'); code['E-0168/code/ref163.py'] = sh('/SSD/actquant_rloop/E-0168/code/ref163.py'); code['E-0168/code/fitref168.py'] = sh('/SSD/actquant_rloop/E-0168/code/fitref168.py')
man = {k: sh(f'/SSD/actquant_rloop/E-0169/p3/items_final/{k}_MANIFEST169.json') for k in ('MATH', 'ZEBRA', 'RULER')}
exp = json.load(open('/SSD/actquant_rloop/E-0169/p3/lock/manifests169.json')); assert man['MATH'] == exp['math']['sha256'] and man['ZEBRA'] == exp['zebra']['sha256'] and man['RULER'] == exp['ruler']['sha256'], 'manifest changed'
L = dict(experiment='E-0170', call='p1', written=time.strftime('%Y-%m-%dT%H:%M:%S'), verdict_rows_opened=False,
    arms=dict(quad='E170_DM=1: d_t(i,j) = frac(t^2 phi + t psi(i,j)) - 1/2, 32-bit integer phase (dithlib170.py)', iid='E170_DM=2: d = hash(sequence seed, t, layer, head, i, j) (registered control)', reference='DB7 with the unchanged codec = E-0169 scoring rows (same items, seeds, engine path, GPU type)'),
    plan_DB7=dict(path='/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', sha256=sh('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt')),
    manifests=dict(sha256=man, path='/SSD/actquant_rloop/E-0169/p3/items_final', note='E-0169 p3 manifests, unchanged, not regenerated'),
    code_sha256=code, engine=dict(path='chunk path E126_BP=0 E169_CHUNK=128, K3 g128 KV, W4, reference codec E168_QUOT=1 E163_RC0=1 E168_REFFIT=1, E126_S=1 auto159 auto_max, E98T_MARGIN=4, MF 512 (RULER 64)', seeds=[162001, 162002], seed_rule='engine seed + item idx (as E-0168 / E-0169; Zebra idx = 40000 + position)', cap=16384, sequence_seed_iid='FNV-1a(prompt ids) xor engine seed'),
    queue=dict(file=f'{X}/p3/queue/queue_score170.txt', sha256=sh(f'{X}/p3/queue/queue_score170.txt'), lines=14, style='E-0169 line format; 2 arms x 7 lines: seed 162001 MATH b0, b1, Zebra; seed 162002 MATH b0, b1, Zebra; RULER (greedy, seed 162001); MATH blocks 2 x 465 by bin and id'),
    analysis=dict(file='code/analysis170.py', sha256=code['code/analysis170.py'], primary='quad - DB7', secondary=['iid - DB7', 'quad - iid'], statistics='paired by item, item-clustered bootstrap (both seeds of an item together), B = 4000, seed 170, percentile 95 % intervals per task (MATH, ZebraLogic, RULER), capped share per contrast',
        frozen_margins=dict(useful_gain='MATH quad - DB7 >= +2.5 pp with its 95 % lower bound > 0 AND no resolved loss on ZebraLogic or RULER (95 % upper bound < 0)', no_useful_gain='95 % upper bound of the MATH difference < +2.5 pp', otherwise='unresolved')),
    stop_rules='phase mismatch between encode and decode, replay gain < 20 % at 255 and 511 on either capture, state bytes != 6,998,368 -> report, launch nothing')
os.makedirs(f'{X}/lock', exist_ok=True); json.dump(L, open(f'{X}/lock/LOCK170.json', 'w'), indent=1); print(json.dumps(L)[:600])
