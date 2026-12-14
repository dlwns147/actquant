"""E-0118 p7 known-answer checks (= cmp118p4 + A0 rows skipped + a pass/fail exit code):
 (a) token equality of row-file pairs (same ids) -> must be all identical;
 (b) per timing record with a cap: run-time evicted-token / evicting-row counters == sum of the rows' deterministic ledger trajectories, compaction
     check_fail 0, slot_mismatch 0, ring_zero 0, over_rows 0, over_M rows 0.
  python3 cmp118p7.py <dir> <out.json> [fileA fileB ...]   exit 0 = all pass, 3 = a check failed"""
import glob, json, sys
d, outf = sys.argv[1:3]
def load(f): return {json.loads(l)['id']: json.loads(l) for l in open(f'{d}/{f}')}
out = dict(pairs={}, counters={}); bad = []
for A, B in zip(sys.argv[3::2], sys.argv[4::2]):
    a, b = load(A), load(B); ids = sorted(set(a) & set(b)); same = 0; first = []
    for i in ids:
        ga, gb = a[i]['gen_ids'], b[i]['gen_ids']
        if ga == gb: same += 1
        else: first.append((i, next((k for k in range(min(len(ga), len(gb))) if ga[k] != gb[k]), min(len(ga), len(gb))), len(ga), len(gb)))
    out['pairs'][f'{A} vs {B}'] = dict(n=len(ids), identical=same, diffs=first)
    print(f'{A} vs {B}: {same}/{len(ids)} token-identical; differing (id, first diff, len A, len B): {first}')
    if same != len(ids) or not ids: bad.append(f'{A} vs {B}')
for fn in sorted(glob.glob(f'{d}/timing_*.jsonl')):
    lbl = fn.split('timing_')[1][:-6]
    rows = [json.loads(x) for x in open(f'{d}/{lbl}.jsonl')]
    for l in open(fn):
        t = json.loads(l)
        if t['arm'] == 'A0' or not t.get('M'):
            print(f"{lbl}: A0 rows {len(rows)} preempted {sum(r['preempted'] > 0 for r in rows)}"); continue
        sim = sum(r['evicted_prompt'] for r in rows); simr = sum(r['evicted_prompt'] > 0 for r in rows)
        p4 = t.get('p4') or {}; e = t.get('e113') or {}
        rt = p4.get('evicted_tokens', 0); rtr = p4.get('evict_rows', 0)
        c = dict(rt=rt, sim=sim, rows_rt=rtr, rows_sim=simr, check_ok=e.get('check_ok'), check_fail=e.get('check_fail'), slot_mismatch=e.get('slot_mismatch'),
                 ring_zero=p4.get('ring_zero_rows', 0), ring_ok=p4.get('ring_ok_rows', 0), over_rows=(t.get('e118') or {}).get('over_rows'),
                 preempted=sum(r['preempted'] > 0 for r in rows), over_M=sum(r['over_M'] for r in rows), max_c_minus_p=e.get('max_c_minus_p'))
        ok = rt == sim and rtr == simr and not c['check_fail'] and not c['slot_mismatch'] and not c['ring_zero'] and not c['over_rows'] and not c['over_M']
        c['ok'] = ok; out['counters'][lbl] = c
        if not ok: bad.append(lbl)
        print(f"{lbl}: rows {len(rows)} evicted tokens run-time {rt} vs ledger sim {sim} ({'OK' if rt == sim else 'MISMATCH'}), rows {rtr} vs {simr}; "
              f"check_ok {c['check_ok']} fail {c['check_fail']} slot_mismatch {c['slot_mismatch']} ring_zero {c['ring_zero']} ring_ok {c['ring_ok']} "
              f"over_rows {c['over_rows']} preempted {c['preempted']} over_M {c['over_M']} -> {'PASS' if ok else 'FAIL'}")
out['failed'] = bad
json.dump(out, open(outf, 'w'), indent=1)
print('ALL PASS' if not bad else f'FAILED: {bad}')
sys.exit(3 if bad else 0)
