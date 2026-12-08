"""E-0013 attempt 3: merge per-task e0013_prep.py outputs (<out>/part_<task>/{split.json,panel_items.jsonl}) into <out>/split.json and
<out>/panel_items.jsonl, tasks in the fixed TASKS order (file manipulation only; content identical to a single all-task run).
    python3 tests/rloop/e0013_prep_merge.py <out>"""
import json, os, sys
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
out = sys.argv[1]; SPLIT = {}; lines = []
for t in TASKS:
    d = os.path.join(out, f'part_{t}'); s = json.load(open(os.path.join(d, 'split.json'))); assert list(s) == [t], (t, list(s)); SPLIT.update(s)
    L = open(os.path.join(d, 'panel_items.jsonl')).read().splitlines(); assert L and all(json.loads(x)['task'] == t for x in L); lines += L
    print(f'[merge] {t}: {len(L)} panel items, {s[t]["n_panel_eligible"]} eligible, reserved share {s[t]["reserved_share"]:.3f}', flush=True)
json.dump(SPLIT, open(os.path.join(out, 'split.json'), 'w'), indent=0)
open(os.path.join(out, 'panel_items.jsonl'), 'w').write('\n'.join(lines) + '\n'); print('[merge] done', len(lines), flush=True)
