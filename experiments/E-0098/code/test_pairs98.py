"""CPU check: state98.kv_specs rebuilds every A row's KV configuration from the JSON pick on disk -> with the no-codec path it reproduces that row's per-trace dNLL bitwise (tiny model of freeze98 --tiny). Run after `freeze98.py --tiny --rows a1,..,a5 ...`.
Usage: test_pairs98.py <freeze_tiny out dir>; writes results/tests/pairs98_cpu.json."""
import json, os, runpy, shutil, sys, tempfile
src = os.path.abspath(sys.argv[1]); tmp = tempfile.mkdtemp(); shutil.copy(src + '/rows.json', tmp)
sys.argv = ['freeze98.py', '--tiny', '--rows', 'none', '--out', tmp]
g = runpy.run_path(os.environ['E98'] + '/code/freeze98.py'); shutil.rmtree(tmp)
import state98 as S
rows, TR, model, att, lpfp = g['rows'], g['TR'], g['model'], g['att'], g['lpfp']; res = {}
for name in ('A2', 'A3', 'A3p', 'A4', 'A5'):
    lps = S.lp_batch(model, [dict(ids=t['ids'], L=t['L'], specs=S.kv_specs(name, rows[name]['pick'], att, t['L'])) for t in TR])
    per = [float((lpfp(i) - lp).mean()) for i, lp in enumerate(lps)]; res[name] = per == rows[name]['per_trace']
res['passed'] = all(res.values()); json.dump(res, open(os.environ['E98'] + '/results/tests/pairs98_cpu.json', 'w')); print(res); sys.exit(0 if res['passed'] else 1)
