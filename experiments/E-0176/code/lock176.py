"""E-0176 p1: write LOCK176.json (panel, plans, code, analysis rules, shrink rule, stop rules) with sha256s. Run in aqrl_main BEFORE any arm row. usage: python3 lock176.py"""
import json, hashlib, os, datetime
E = '/SSD/actquant_rloop/E-0176'; sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
M = json.load(open(f'{E}/lock/panel_math176.json')); Z = json.load(open(f'{E}/lock/panel_zebra176.json'))
L = dict(experiment='E-0176 p1', plan_step='1220-0838-G_80 S2', frozen_at=datetime.datetime.now().isoformat(timespec='seconds'),
  panel=dict(math=dict(n=len(M), sha256=sh(f'{E}/lock/panel_math176.json')), zebra=dict(n=len(Z), sha256=sh(f'{E}/lock/panel_zebra176.json')), freshness=sh(f'{E}/lock/freshness176.json'),
             sampling='MATH: E-0120 pool, per level seeded shuffle (Random(176)), first k fresh by id/text audit, k = 20/50/80/100/110 for Level 1..5; ZebraLogic: generator seed 176003 (mix176.json), strata = grid, rank by Random(177). No model output of any arm was read.'),
  shrink_rule='if the preflight projects > 32 GPU-h: keep per stratum the first ceil(f * n_stratum) items by rank (f in (0,1]); seeds (162001, 162002) and the 16,384-token cap are never reduced below that',
  arms=dict(a1=dict(row='K3P', plan='DB7', kv='K3 g128', state='DB7 nearest PW-S8'), a2=dict(row='K3P', plan='F32', kv='K3 g128', state='fp32 (all heads 32 bits, DB7 metadata)'),
            a3=dict(row='B16P', plan='DB7', kv='bf16', state='DB7 nearest PW-S8'), a4=dict(row='B16P', plan='F32', kv='bf16', state='fp32 = A0')),
  plans={f: sh(f'{E}/plans/{f}.pt') for f in ('DB7', 'F32')}, seeds=[162001, 162002], cap=16384, path='128-token chunk path (E126_BP=0 E169_CHUNK=128), reference-codec env of env168e.sh, sampler prod, thinking on',
  code={f: sh(f'{E}/code/{f}') for f in ('run176.py', 'serve176.sh', 'queue176.sh', 'score176.py', 'analyze176.py', 'chunk169.py', 'mkpanel176.py', 'chain176.sh')},
  analysis='analyze176.py as hashed above: item-clustered bootstrap B=4000 rng 176, sup-t simultaneous 95% band over {6 contrasts x cap rate, accuracy} per (task, stratum); strata all + reference-length bins of arm a4 seed s1; transition tables; open vs post-thinking caps; repetition onset (first repeated 64-gram)',
  prediction='state@K3 cap-rate effect > half of the joint cap-rate gap (A0 - DB7/K3); KV@DB7 effect not resolved. The plan registers no forecast.',
  stop_rules='identity check fails; projected cost > 32 GPU-h after the preflight (then shrink the panel by the rule above, never the cap)')
json.dump(L, open(f'{E}/lock/LOCK176.json', 'w'), indent=1); print(json.dumps(L)[:1500])
