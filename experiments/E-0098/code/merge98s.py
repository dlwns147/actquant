"""exec_8: merge <E98>/results/freeze_{s2,s4}/state_scores.shard*.jsonl into state_scores.jsonl, de-duplicated by key.
Usage: python3 merge98s.py s2|s4 [--status].  --status: read-only coverage count (safe while jobs run).
Merge refuses unless the main run and every shard have an end line in jobs.jsonl; a key with two different values is an error (nothing written). The old main file is kept as state_scores.jsonl.premerge."""
import glob, json, os, shutil, sys
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s = sys.argv[1]; status = '--status' in sys.argv
NEED = dict(s2=288, s4=624)[s]; RUNS = dict(s2=['s2', 's2-shard0', 's2-shard1', 's2-shard2'], s4=['s4', 's4-shard0'])[s]
d = f'{X}/results/freeze_{s}'; main = d + '/state_scores.jsonl'; seen, bad, n, dup = {}, [], {}, 0
for p in [main] + sorted(glob.glob(d + '/state_scores.shard*.jsonl')):
    for l in open(p):
        if not l.endswith('\n'): continue      # a line still being written
        r = json.loads(l); k, v = r['key'], r['dnll']; n[os.path.basename(p)] = n.get(os.path.basename(p), 0) + 1
        if k in seen:
            dup += 1
            if seen[k] != v: bad.append((k, seen[k], v, p))
        else: seen[k] = v
print(s, 'rows per file', n, '| unique', len(seen), 'of', NEED, '| duplicates', dup, '| conflicting', len(bad))
if bad: sys.exit('ERROR: same key, different values: ' + repr(bad[:5]))
if status: sys.exit(0)
ended = {r['run_id'] for r in map(json.loads, open(X + '/jobs.jsonl')) if r.get('event') == 'end'}
live = [x for x in RUNS if 'E-0098-' + x not in ended]
if live: sys.exit(f'refused: no end line yet for {live}')
assert len(seen) <= NEED, 'more keys than the plan'
if not os.path.exists(main + '.premerge'): shutil.copy(main, main + '.premerge')
open(main + '.new', 'w').write(''.join(json.dumps(dict(key=k, dnll=v)) + '\n' for k, v in seen.items())); os.replace(main + '.new', main)
print('merged', len(seen), '->', main, '' if len(seen) == NEED else f'(INCOMPLETE: {NEED - len(seen)} rows missing; the freeze98.py rerun scores them)')
