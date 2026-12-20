"""E-0177 p1: write LOCK177.json (arms, items, ledgers, code, analysis rules, stop rules) with sha256s BEFORE any verdict row. Run in aqrl_main (python3). Preflight rows (one item per task per arm) are not verdict rows."""
import json, hashlib, datetime
E = '/SSD/actquant_rloop/E-0177'; sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
L = dict(experiment='E-0177 p1', plan_step='1220-1342-G_80 S2', frozen_at=datetime.datetime.now().isoformat(timespec='seconds'),
  items=dict(math=dict(n=441, sha256=sh(f'{E}/items/math.json'), source='E-0172 MATH_MANIFEST172'), zebra=dict(n=546, sha256=sh(f'{E}/items/zebra.json'), source='E-0172 ZEBRA_MANIFEST172')), seeds=[172001, 172002], cap=16384, kv='K3 g128', sampler='prod, thinking on',
  arms={'g7n': 'GGA+PW rule at 7 MB native (plan G7 = E-0168 plan_G7), nearest, E-0173 engine DM0', 'd7n': 'Eq. 8 DP DB7 nearest (DM0)', 'd7q': 'Eq. 8 DP DB7 quad (DM1)',
        'st91': 'STEP+PW native at 9,108,064 B (plan_STEP579, repository codec path of E-0164), nearest DM0', 'd91n': 'Eq. 8 DP 9,108,064 B nearest', 'd91q': 'same, quad',
        'pc109': 'PACE-4/8 native, fp32 scales, INT8 buffer, 10,911,744 B (E-0160 run131r path: vLLM, prompt cut 256, rounding every 8 tokens; seed = S + idx)', 'd109n': 'Eq. 8 DP 10,911,584 B nearest (DM0)', 'd109q': 'same, quad (DM1)'},
  plans={f: sh(f'{E}/plans/{f}.pt') for f in ('G7', 'DB7', 'plan_STEP579', 'plan_DP579', 'plan_DP1091')},
  ledger_bytes={'G7/DB7 engine': 6998272, 'STEP579 / DP579': 9108064, 'DP1091': 10911584, 'PACE fp32': 10911744}, ledger_tolerance_B=1024,
  engine_note='all arms except pc109 run in the E-0173 (E-0170) engine; pc109 runs in the E-0160 vLLM path: the native PACE codec exists only there. Cross-engine contrast pc109 vs d109n/d109q is labelled as such; a same-engine PACE-vs-DP row (d109n on run131) is not in this lock.',
  code={f: sh(f'{E}/code/{f}') for f in ('serve177.sh', 'pace177.sh', 'queue177.sh', 'mkqueue177.py', 'mkdp1091.py', 'score177.py', 'analyze177.py', 'ledgers177.sh')},
  analysis='analyze177.py as hashed: paired item-clustered bootstrap B=4000 rng 177, sup-t simultaneous 95% over {9 contrasts x accuracy, cap rate, finished accuracy} per (task, stratum); strata all, MATH manifest bin, Zebra grid; contrasts per cap DPn-native, DPq-native, DPq-DPn',
  prediction='Eq. 8 DP above each native published model by 7-20 MATH points at its cap (E-0156, E-0168); rival: native paths close the gap',
  stop_rules='a native ledger differs from E-0160 p1 by more than 1 KB; a native path fails reference parity on the preflight item; no amendment after the first main row')
json.dump(L, open(f'{E}/lock/LOCK177.json', 'w'), indent=1); print(json.dumps(L)[:600])
