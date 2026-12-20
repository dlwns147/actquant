"""E-0173 p1: write results/lock/LOCK173.json (login node, reads the cluster asset tree; no verdict row exists)."""
import json, hashlib, time, sys, os
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop'; R = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0173'
sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {f'code/{f}': sh(f'{R}/code/{f}') for f in ['dithlib170.py', 'd170.py', 'patch170.py', 'patch173.py', 'run170.py', 'serve170.sh', 'env170e.sh', 'env170_quad.sh', 'env170_srq.sh', 'env170_b2.sh', 'env170_nearest.sh',
        'queue_score170.sh', 'mkqueue173.py', 'gate173.py', 'collect173.py', 'analysis173.py', 'ktest170.py', 'test170.py', 'ledger170.py', 'dith173.py', 'stages/qual.sh', 'slurm173.sbatch']}
for f in ('eng/e126/gdn126s.py', 'eng/code/w3/gdn126s.py', 'eng/e126/engine98y.py', 'p1/run169.py', 'p1/chunk169.py', 'p1/ref169base.py', 'E-0169/p4/code/score169.py', 'E-0168/code/ref163.py', 'E-0168/code/fitref168.py'):
    code[f] = sh(f'{A}/E-0173/{f}' if f.startswith(('eng', 'p1')) else f'{A}/{f}')
man = {k: sh(f'{A}/E-0169/p3/items_final/{k}_MANIFEST169.json') for k in ('MATH', 'ZEBRA')}
exp = json.load(open(f'{A}/E-0169/p3/lock/manifests169.json')); assert man['MATH'] == exp['math']['sha256'] and man['ZEBRA'] == exp['zebra']['sha256'], 'manifest hashes differ from E-0169'
L = dict(experiment='E-0173', call='p1', written=time.strftime('%Y-%m-%dT%H:%M:%S'), verdict_rows_opened=False,
    arms=dict(nearest='HX1017, E170_DM=0 (E-0169 p4 rows, reused only if the switch-off sha equals E-0170 c8bd92c0 = gate173 checks it)', quad='E170_DM=1 (shared control)', srq='E170_DM=3: A1 SR-q, plain nearest decode, one shared int32 encode count per row', b2='E170_DM=4: B2, quad encode, decode s z'),
    plan_HX1017=dict(path='/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt', sha256=sh(f'{A}/E-0169/p4/PLANS/HX1017.pt'), ledger_bytes_brief=6997856),
    manifests=dict(sha256=man, path='/SSD/actquant_rloop/E-0169/p3/items_final', p4_blocks='/SSD/actquant_rloop/E-0169/p4/queue/MATH_b0.json, MATH_b1.json', p4_blocks_sha256={k: sh(f'{A}/E-0169/p4/queue/{k}.json') for k in ('MATH_b0', 'MATH_b1')}, note='unchanged'),
    code_sha256=code, engine='chunk path E126_BP=0 E169_CHUNK=128, K3 g128 KV, W4, reference codec E168_QUOT=1 E163_RC0=1 E168_REFFIT=1, E126_S=1 auto159 auto_max, E98T_MARGIN=4, MF 512',
    seeds=[162001, 162002], cap=16384, tasks=['math (930)', 'zebra (546)'], ruler='not run (user G-99)',
    analysis='analysis173.py: paired by item, clustered over both seeds, B=4000, seed 173, 95 % percentile; margin +2.5 pp MATH with lower bound > 0 and > 2 SE, no resolved Zebra loss; winner rule in the docstring',
    gates='gate173.py per arm before every queue line (replay at t=63 vs nearest, divergence, switch-off sha, stage/join checks, ledger arrays)',
    queue=dict(file='/SSD/actquant_rloop/E-0173/p3/queue/queue_score173.txt', sha256=sh(f'{A}/E-0173/p3/queue/queue_score173.txt'), lines=18))
L['amendments'] = dict(file='results/lock/amend173.json', sha256=sh(f'{R}/results/lock/amend173.json'), applied='p3 (before any verdict row)')
L['p3_stage_fix'] = 'stages/qual.sh: log paths absolute ($X/out), cd $X/out; p1all173.sh, chain173.sh added; E-0173/p1 holds a copy of E-0170/p1/*.py (chunk169 import)'
os.makedirs(f'{R}/results/lock', exist_ok=True); json.dump(L, open(f'{R}/results/lock/LOCK173.json', 'w'), indent=1); print('lock written', len(code), 'code hashes')
