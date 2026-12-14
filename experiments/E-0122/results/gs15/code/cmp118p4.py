"""E-0118 p4 known-answer checks on run118L rows: (a) token equality of two row files (same ids), (b) runtime evicted-token counter of each
timing record == sum of the rows' deterministic ledger trajectories (feas118p4.traj).  python cmp118p4.py <dir> <fileA> <fileB> [...pairs]"""
import glob, json, sys
d = sys.argv[1]
def load(f): return {json.loads(l)['id']: json.loads(l) for l in open(f'{d}/{f}')}
out = {}
for A, B in zip(sys.argv[2::2], sys.argv[3::2]):
    a, b = load(A), load(B); ids = sorted(set(a) & set(b)); same = 0; first = []
    for i in ids:
        ga, gb = a[i]['gen_ids'], b[i]['gen_ids']
        if ga == gb: same += 1
        else: first.append((i, next((k for k in range(min(len(ga), len(gb))) if ga[k] != gb[k]), min(len(ga), len(gb))), len(ga), len(gb)))
    out[f'{A} vs {B}'] = dict(n=len(ids), identical=same, diffs=first)
    print(f'{A} vs {B}: {same}/{len(ids)} token-identical; differing (id, first diff, len A, len B): {first}')
for fn in sorted(glob.glob(f'{d}/timing_*.jsonl')):
    for l in open(fn):
        t = json.loads(l); lbl = fn.split('timing_')[1][:-6]
        rows = [json.loads(x) for x in open(f'{d}/{lbl}.jsonl')]
        sim = sum(r['evicted_prompt'] for r in rows); simr = sum(r['evicted_prompt'] > 0 for r in rows)
        rt = (t.get('p4') or {}).get('evicted_tokens', 0); rtr = (t.get('p4') or {}).get('evict_rows', 0)
        e = t.get('e113') or {}
        print(f"{lbl}: rows {len(rows)} evicted tokens run-time {rt} vs ledger sim {sim} ({'OK' if rt == sim else 'MISMATCH'}), rows {rtr} vs {simr}; "
              f"check_ok {e.get('check_ok')} fail {e.get('check_fail')} slot_mismatch {e.get('slot_mismatch')} ring_zero {(t.get('p4') or {}).get('ring_zero_rows', 0)} "
              f"over_rows {(t.get('e118') or {}).get('over_rows')} preempted {sum(r['preempted'] > 0 for r in rows)} over_M {sum(r['over_M'] for r in rows)} s32 {(t.get('s32') or {}).get('row0_layer_prefills', 0)} row0")
        out[lbl] = dict(rt=rt, sim=sim, rows_rt=rtr, rows_sim=simr, e113=e, p4=t.get('p4'))
json.dump(out, open(f'{d}/cmp118p4.json', 'w'), indent=1)
