"""E-0038: rebuild the frozen verdict panel from the 12-04 per-task parts (results/panel/part_<task>.{jsonl,json}) with the
registered merge (t13_dependency_poc.py phase_lockpanel, copied: TASKS order, input_sha256 dropped, json.dumps default=str).
results/panel/panel_items.jsonl itself is a truncated restore (12-09 21:56, 599 complete lines) and is not used or touched.
Checks: every part hold false and 221 distinct clusters; the rebuild is byte-equal to the complete prefix of the restored file
(when present); when --check_verdict is given, every prompt hash (input_sha256) of the 12-04/12-07 verdict outputs equals the
part's hash for the same (task, cluster), and the cluster sets are identical.
usage: python3 rebuild_panel.py --out <dir> [--check_verdict results/verdict]  -> <dir>/panel_items.jsonl, prompt_sha256.json"""
import argparse, json, os
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0038'
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--check_verdict', default=None)
a = ap.parse_args()
rows = []
for t in TASKS:
    rep = json.load(open(f'{E}/results/panel/part_{t}.json')); assert not rep['hold'] and rep['n_final'] == 221, (t, rep)
    rs = [json.loads(x) for x in open(f'{E}/results/panel/part_{t}.jsonl')]
    assert len(rs) == 221 and len({r['cluster'] for r in rs}) == 221 and all(r['task'] == t for r in rs), t
    rows += rs
s = ''.join(json.dumps({k: v for k, v in r.items() if k != 'input_sha256'}, default=str) + '\n' for r in rows).encode()
old = f'{E}/results/panel/panel_items.jsonl'
if os.path.exists(old):
    pre = open(old, 'rb').read(); pre = pre[:pre.rfind(b'\n') + 1]
    assert s[:len(pre)] == pre, 'rebuild differs from the restored panel prefix'
sh = {f"{r['task']}|{r['cluster']}": r['input_sha256'] for r in rows}
if a.check_verdict:
    vk = {}
    for t in TASKS:
        for x in open(f'{a.check_verdict}/{t}/dependency_pick.jsonl'):
            r = json.loads(x); vk[f"{r['task']}|{r['cluster']}"] = r['input_sha256']
    assert set(vk) == set(sh), 'cluster sets differ'
    bad = [k for k in vk if vk[k] != sh[k]]; assert not bad, f'{len(bad)} prompt hash mismatches'
os.makedirs(a.out, exist_ok=True)
open(f'{a.out}/panel_items.jsonl', 'wb').write(s); json.dump(sh, open(f'{a.out}/prompt_sha256.json', 'w'), indent=0)
print('PANEL_REBUILT', len(rows), 'bytes', len(s), 'restored-prefix lines', pre.count(b'\n') if os.path.exists(old) else None,
      'verdict hashes checked', bool(a.check_verdict))
