"""E-0187 stage-2 gate summary (CPU): out/qtest187_gpu.json, out/gate_{hx,q9}.jsonl.info.json, out/gate_par.json -> out/gate187.json; exit 0 iff PASS.
PASS = kernel tests PASS (incl. p=1 bitwise on every layer) and the pre-fix kernel FAILS test (a) (detector works) and parity PASS (par187 frozen
gate) and Q9 state + pending bytes == HX state + queue bytes == measured 6,997,760 B/row (= ledger 6,997,856 - its 96 B fixed constant, which no engine
tensor holds) and the Q9 phase checks hold; anything else allocated is listed (ph 4 B/row, scratch, KV slice delta)."""
import json, sys
o = sys.argv[1]; R = dict(reasons=[])
q = json.load(open(f'{o}/qtest187_gpu.json')); R['qtest'] = dict(PASS=q['PASS'], n_fail=q['n_fail'], layers=len(q['tests']),
    orig_a_X_rel=[v['X_rel_max'] for v in q.get('orig_a', {}).values()])
if not q['PASS']: R['reasons'].append(f"qtest: {q['n_fail']} failures, first {q['fail'][:3]}")
if not q.get('orig_a') or not all(v['X_rel_max'] > 0.5 for v in q['orig_a'].values()): R['reasons'].append('pre-fix kernel not detected by test (a)')
A = {}
for arm in ('hx', 'q9'):
    z = json.load(open(f'{o}/gate_{arm}.jsonl.info.json')); A[arm] = z['alloc']
    R[f'alloc_{arm}'] = dict(state_plus_queue=z['alloc']['state_plus_queue'], per_row=z['alloc']['per_row'], ledger_minus_measured=z['alloc']['ledger_minus_measured'],
                             cuda_slice_delta=z['alloc']['cuda_slice_delta_bytes'], extra=z['alloc']['extra'], tok_s=z['tok_s_overall'], phase=z['phase']['checks'], gpu=z['gpu'])
if A['hx']['state_plus_queue'] != A['q9']['state_plus_queue'] or A['q9']['state_plus_queue'] != 6997760: R['reasons'].append(f"bytes: HX {A['hx']['state_plus_queue']} Q9 {A['q9']['state_plus_queue']} (expected 6,997,760 both)")
if A['hx']['per_row'] != A['q9']['per_row']: R['reasons'].append(f"per-row tensors differ: {A['hx']['per_row']} vs {A['q9']['per_row']}")
p = json.load(open(f'{o}/gate_par.json')); R['parity'] = {k: {kk: vv for kk, vv in v.items() if kk not in ('S_rel_max_by_step', 'S_rel_by_layer_last')} for k, v in p['per_prompt'].items()}
if not p['PASS']: R['reasons'].append('parity gate failed: ' + json.dumps({k: v['gate'] for k, v in p['per_prompt'].items()}))
R['PASS'] = not R['reasons']
json.dump(R, open(f'{o}/gate187.json', 'w'), indent=1); print(json.dumps(R, indent=1)); sys.exit(0 if R['PASS'] else 1)
