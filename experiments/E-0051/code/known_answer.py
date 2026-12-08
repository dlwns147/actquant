"""Known-answer contrast for finalize.py (the production scorer): copy the smoke raw outputs to <tmp>, change the packed
arm by known amounts, rerun finalize.py and check that each registered difference comes out with the predicted sign
and size.  python3 code/known_answer.py <smoke raw dir> <tmp dir>
  K1 llama/b3_g32_t1: packed J := fake J x 1.05 (gov + wiki)  -> rel_diff = +0.05000 exactly on both corpora, c2 fails
  K2 qwen3/s0le6 json_000: packed exact := 0 (fake 1)            -> diff_pp = -50.0 (n = 2), c3_json fails for s0le6
  K3 llama/b2_g128_t1: packed J := fake J of b3_g32_t1 x 0.5      -> packed ranks b2_g128_t1 below b3_g32_t1 while fake ranks
                                                                    it above: c1 identical = False, tau_b = -1"""
import json, os, shutil, subprocess, sys
src, tmp = sys.argv[1:]
shutil.rmtree(tmp, ignore_errors=True); shutil.copytree(src, tmp)
def rows(run, cfg):
    p = os.path.join(tmp, run, cfg, 'rows.jsonl'); return p, [json.loads(l) for l in open(p)]
def write(p, R):
    open(p, 'w').write(''.join(json.dumps(r) + '\n' for r in R))
L, Q = 'E-0051-smoke3-llama', 'E-0051-smoke3-qwen3'
p, R = rows(L, 'b3_g32_t1'); fk = {r['item']: r['value'] for r in R if r['mode'] == 'fake'}
for r in R:
    if r['mode'] == 'packed' and r['phase'] == 'j': r['value'] = fk[r['item']] * 1.05
write(p, R); fk_b3 = fk
p, R = rows(Q, 's0le6')
for r in R:
    if r['mode'] == 'packed' and r['item'] == 'json_000': r['value'] = 0.0
write(p, R)
p, R = rows(L, 'b2_g128_t1')
for r in R:
    if r['mode'] == 'packed' and r['phase'] == 'j': r['value'] = fk_b3[r['item']] * 0.5
write(p, R)
out = os.path.join(tmp, '_out')
subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'finalize.py'), '--raw', tmp, '--out', out], check=True,
               stdout=subprocess.DEVNULL)
M = json.load(open(os.path.join(out, 'metrics.json'))); A = json.load(open(os.path.join(out, 'acceptance.json')))
chk = []
for k in ('jsd_gov', 'jsd_wt2'):
    v = M['llama']['b3_g32_t1'][k]['rel_diff']; chk.append((f'K1 rel_diff {k}', 0.05, v, abs(v - 0.05) < 1e-6))
chk.append(('K1 c2 fails, b3_g32_t1 listed', True, any(f[0] == 'b3_g32_t1' for f in A['llama']['c2_rel_J']['fails']),
            any(f[0] == 'b3_g32_t1' for f in A['llama']['c2_rel_J']['fails'])))
v = M['qwen3']['s0le6']['json_exact']['diff_pp']; chk.append(('K2 diff_pp json s0le6', -50.0, v, abs(v + 50) < 1e-9))
chk.append(('K2 c3_json fails s0le6', ['s0le6'], A['qwen3']['c3_json']['fails'], A['qwen3']['c3_json']['fails'] == ['s0le6']))
for c in ('c1_rank_gov', 'c1_rank_wiki'):
    e = A['llama'][c]; chk.append((f'K3 {c} identical / tau_b', (False, -1.0), (e['identical'], e['tau_b']),
                                   e['identical'] is False and abs(e['tau_b'] + 1) < 1e-9 and e['pass_'] is False))
for c in chk:
    print(json.dumps(dict(check=c[0], expected=c[1], actual=c[2], ok=bool(c[3]))))
print('KNOWN_ANSWER', 'PASS' if all(c[3] for c in chk) else 'FAIL')
shutil.rmtree(tmp)
