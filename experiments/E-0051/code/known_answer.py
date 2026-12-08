"""Known-answer contrast for finalize.py (the production scorer) and for the score.py path (exec_6).
Copies the smoke raw outputs to <tmp>, changes the packed (or fake) arm by known amounts, reruns finalize.py with the
smoke's expected ids, and checks that each registered difference comes out with the predicted sign and size.
  python3 code/known_answer.py <smoke raw dir> <tmp dir> <cfgs.json>
  K0 unchanged smoke                                              -> complete, finalize.done written; score.py row value per
                                                                     model = share of passing acceptance units, met iff all pass
  K6 every packed row := its fake row (value, value_all512)       -> rel_diff 0, diff_pp 0, identical ranks: every criterion
                                                                     passes; score.py promote (both rows met, value 1.0)
  K1 llama/b3_g32_t1: packed J := fake J x 1.05 (gov + wiki)      -> rel_diff = +0.05000 exactly on both corpora, c2 fails
  K2 qwen3/s0le6 json_000: packed exact := 0 (fake 1)             -> diff_pp = -50.0 (n = 2), c3_json fails for s0le6
  K3 llama/b2_g128_t1: packed J := fake J of b3_g32_t1 x 0.5      -> ranking flips: identical False, tau_b = -1, c1 fails
  K4 llama/b3_g32_t1 niah_001 packed row deleted                  -> llama incomplete (1 missing row), every llama criterion
                                                                     fails, finalize.done absent; qwen3 unaffected
  K5 llama gov: fake J of b2_g128_t1 := fake J of b3_g32_t1 (tie), packed J of b2_g128_t1 := 0.9 x that (tie broken)
                                                                  -> tie-aware ranks differ (identical False; argsort would say
                                                                     identical), tau_b undefined -> c1_rank_gov fails
  K7 llama/b3_g32_t1 gov packed J := NaN (row 'nan' flag left 0) -> finalize exits 0 and writes acceptance.json; llama
                                                                     c1_rank_gov unevaluable naming (b3_g32_t1, packed), pass
                                                                     False; c2 lists b3_g32_t1/gov undefined; c4 fails naming
                                                                     b3_g32_t1; c1_rank_wiki and qwen3 as in K0 (exec_8)
  K8 llama/b2_g128_t1 wiki fake J := 0 (packed unchanged > 0)    -> rel_diff None, c2 fails listing (b2_g128_t1, wiki)
                                                                     undefined, its c2 per-unit row 0; other criteria as K0
  K9 qwen3/s0le6 sanity.json: decode1_logit_maxabs := NaN and a 'nonfinite' entry; llama b2_g128_t1 sanity.json (old
     format, no 'nonfinite' key): layers[0].k.rel_mean := NaN  -> c4 fails for both models naming s0le6 / b2_g128_t1;
                                                                     every other criterion as in K0 (exec_8)
     exec_9: the qwen3 'nonfinite' entries have phase_sanity's exact record shape (cfg included): one decode-logit entry
     dict(cfg, what, value) and one cache entry dict(cfg, layer, what, nonfinite_packed, nonfinite_fake, rel_mean)
  K10 llama/b3_g32_t1 json: fake keeps only json_000, packed only json_001 (zero common items) -> finalize exits 0;
     diff / diff_pp None, c3_json fails for b3_g32_t1 with 'no common items'; llama incomplete (2 missing rows, no_common_items
     ['b3_g32_t1/json']), every llama criterion fails, no finalize.done; qwen3 as in K0 (exec_9)
  every case: acceptance.json, metrics.json, finalize.done and every per_unit.jsonl / outputs.jsonl line parse as STRICT JSON
     (no NaN / Infinity tokens) (exec_9)
score.py: a scratch copy of the experiment whose prereg.md carries
  ```predictions  {role: win, metric: acceptance, group: qwen3 | llama, direction: above, threshold: 0.999}
(lock recomputed for the copy only) scores K6 -> promote (both rows met), K1+K2+K3 -> hold (both not met), K4 -> llama
not met, qwen3 as in K0."""
import hashlib, json, os, shutil, subprocess, sys

src, tmp, cfgs_json = sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
L, Q = 'E-0051-smoke4-llama', 'E-0051-smoke4-qwen3'  # sanity / json / niah rows (smoke4)
LJ = 'E-0051-smoke7-llama'  # J rows (exec_9 stride-128 re-run)
EXPECT = 'qwen3=s0le6;llama=b3_g32_t1,b2_g128_t1'
NI = 'gov=1,wiki=1,json=2,niah=2'
shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
PRED = ('\n```predictions\n- {role: win, metric: acceptance, group: qwen3, direction: above, threshold: 0.999}\n'
        '- {role: win, metric: acceptance, group: llama, direction: above, threshold: 0.999}\n```\n')
SE = os.path.join(tmp, 'scoreexp')  # scratch experiment for score.py
os.makedirs(SE)
pre = open(os.path.join(EXP, 'prereg.md')).read() + PRED
open(os.path.join(SE, 'prereg.md'), 'w').write(pre)
open(os.path.join(SE, 'prereg.lock'), 'w').write(hashlib.sha256(pre.encode()).hexdigest() + '  prereg.md\n')


def case(name, mutate):
    raw = os.path.join(tmp, name, 'raw'); shutil.copytree(src, raw)
    mutate(raw)
    out = os.path.join(SE, name)
    p = subprocess.run([sys.executable, os.path.join(HERE, 'finalize.py'), '--raw', raw, '--out', out, '--cfgs_json', cfgs_json,
                        '--expect', EXPECT, '--n_items', NI], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    STRICT.append((name, strict_ok(out)))
    sc = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'score.py'), SE, '--results', name, '--boot', '200'],
                        capture_output=True, text=True, cwd=ROOT)
    assert sc.returncode == 0, sc.stderr[-2000:]
    S = json.loads(sc.stdout)
    return (json.load(open(os.path.join(out, 'metrics.json'))), json.load(open(os.path.join(out, 'acceptance.json'))),
            os.path.exists(os.path.join(out, 'finalize.done')), S)


STRICT = []


def _no_const(x):
    raise ValueError(f'nonstandard JSON constant {x}')


def strict_ok(out):
    """Every JSON file finalize.py wrote parses with NaN / Infinity rejected."""
    for fn in ('acceptance.json', 'metrics.json', 'finalize.done'):
        f = os.path.join(out, fn)
        if os.path.exists(f):
            try:
                json.loads(open(f).read(), parse_constant=_no_const)
            except ValueError as e:
                return f'{fn}: {e}'
    for fn in ('per_unit.jsonl', 'outputs.jsonl'):
        for i, ln in enumerate(open(os.path.join(out, fn))):
            try:
                json.loads(ln, parse_constant=_no_const)
            except ValueError as e:
                return f'{fn} line {i + 1}: {e}'
    return True


def rows(raw, run, cfg):
    p = os.path.join(raw, run, cfg, 'rows.jsonl'); return p, [json.loads(l) for l in open(p)]


def write(p, R):
    open(p, 'w').write(''.join(json.dumps(r) + '\n' for r in R))


def m_k123(raw):
    p, R = rows(raw, LJ, 'b3_g32_t1'); fk = {r['item']: r['value'] for r in R if r['mode'] == 'fake'}
    for r in R:
        if r['mode'] == 'packed' and r['phase'] == 'j': r['value'] = fk[r['item']] * 1.05
    write(p, R)
    p, R = rows(raw, Q, 's0le6')
    for r in R:
        if r['mode'] == 'packed' and r['item'] == 'json_000': r['value'] = 0.0
    write(p, R)
    p, R = rows(raw, LJ, 'b2_g128_t1')
    for r in R:
        if r['mode'] == 'packed' and r['phase'] == 'j': r['value'] = fk[r['item']] * 0.5
    write(p, R)


def m_k4(raw):
    p, R = rows(raw, L, 'b3_g32_t1')
    write(p, [r for r in R if not (r['mode'] == 'packed' and r['item'] == 'niah_001')])


def m_k5(raw):
    _, R3 = rows(raw, LJ, 'b3_g32_t1'); f3 = {r['item']: r['value'] for r in R3 if r['mode'] == 'fake' and r['phase'] == 'j'}
    p, R = rows(raw, LJ, 'b2_g128_t1')
    for r in R:
        if r['phase'] == 'j' and r['corpus'] == 'gov':
            r['value'] = f3[r['item']] if r['mode'] == 'fake' else 0.9 * f3[r['item']]
    write(p, R)


def m_k6(raw):
    for run in os.listdir(raw):
        for cfg in os.listdir(os.path.join(raw, run)):
            if not os.path.isdir(os.path.join(raw, run, cfg)):
                continue
            p, R = rows(raw, run, cfg)
            fk = {r['item']: r for r in R if r['mode'] == 'fake'}
            for r in R:
                if r['mode'] == 'packed':
                    for k in ('value', 'value_all512'):
                        if k in fk[r['item']]: r[k] = fk[r['item']][k]
            write(p, R)


def m_k7(raw):
    p, R = rows(raw, LJ, 'b3_g32_t1')
    for r in R:
        if r['mode'] == 'packed' and r['phase'] == 'j' and r['corpus'] == 'gov': r['value'] = float('nan')
    write(p, R)


def m_k8(raw):
    p, R = rows(raw, LJ, 'b2_g128_t1')
    for r in R:
        if r['mode'] == 'fake' and r['phase'] == 'j' and r['corpus'] == 'wiki': r['value'] = 0.0
    write(p, R)


def m_k9(raw):
    f = os.path.join(raw, Q, 's0le6', 'sanity.json'); s = json.load(open(f))
    s['decode1_logit_maxabs'] = float('nan')  # exec_9: the exact record shapes phase_sanity (run51.py) emits
    s['nonfinite'] = [dict(cfg='s0le6', what='decode1_logit_maxabs', value=float('nan')),
                      dict(cfg='s0le6', layer=0, what='k_cache', nonfinite_packed=3, nonfinite_fake=0, rel_mean=float('nan'))]
    s['n_nonfinite'] = len(s['nonfinite'])
    json.dump(s, open(f, 'w'))
    f = os.path.join(raw, L, 'b2_g128_t1', 'sanity.json'); s = json.load(open(f))
    s.pop('nonfinite', None); s['layers'][0]['k']['rel_mean'] = float('nan')
    json.dump(s, open(f, 'w'))


def m_k10(raw):
    p, R = rows(raw, L, 'b3_g32_t1')
    R = [r for r in R if not (r['phase'] == 'json' and ((r['mode'] == 'fake' and r['item'] == 'json_001') or
                                                        (r['mode'] == 'packed' and r['item'] == 'json_000')))]
    write(p, R)


def crit(A, m):
    return {k: v['pass_'] for k, v in A[m].items() if isinstance(v, dict) and 'pass_' in v}


def verdict_rows(S):
    return {c['group']: (c['status'], c['value']) for c in S['checks']}


chk = []
M, A0, done, S = case('K0', lambda raw: None)
PU = [json.loads(l) for l in open(os.path.join(SE, 'K0', 'per_unit.jsonl'))]
share = {m: sum(r['value'] for r in PU if r['metric'] == 'acceptance' and r['group'] == m) /
         sum(1 for r in PU if r['metric'] == 'acceptance' and r['group'] == m) for m in A0}
allp = {m: all(v.get('pass_') for k, v in A0[m].items() if isinstance(v, dict) and 'pass_' in v) for m in A0}
vr = verdict_rows(S)
chk.append(('K0 complete + finalize.done', (True, True, True), (A0['qwen3']['complete'], A0['llama']['complete'], done),
            A0['qwen3']['complete'] and A0['llama']['complete'] and done))
chk.append(('K0 score.py row value = share of passing units, met iff all criteria pass', {m: (share[m], allp[m]) for m in A0},
            {m: vr[m] for m in A0}, all(abs(vr[m][1] - share[m]) < 1e-12 and (vr[m][0] == 'met') == allp[m] for m in A0)))

M, A, done, S = case('K6', m_k6)
allpass = all(v.get('pass_') for m in A for k, v in A[m].items() if isinstance(v, dict) and 'pass_' in v)
rd = [M[m][c][k]['rel_diff'] for m in M for c in M[m] for k in ('jsd_gov', 'jsd_wt2')]
chk.append(('K6 packed == fake: rel_diff all 0, every criterion passes, finalize.done', (0.0, True, True), (max(map(abs, rd)), allpass, done),
            max(map(abs, rd)) == 0 and allpass and done))
chk.append(('K6 score.py verdict / rows', ('promote', 'met 1.0', 'met 1.0'), (S['verdict'], verdict_rows(S)),
            S['verdict'] == 'promote' and all(v == ('met', 1.0) for v in verdict_rows(S).values()) and len(S['checks']) == 2))

M, A, done, S = case('K123', m_k123)
for k in ('jsd_gov', 'jsd_wt2'):
    v = M['llama']['b3_g32_t1'][k]['rel_diff']; chk.append((f'K1 rel_diff {k}', 0.05, v, abs(v - 0.05) < 1e-6))
fl = any(f[0] == 'b3_g32_t1' for f in A['llama']['c2_rel_J']['fails'])
chk.append(('K1 c2 fails, b3_g32_t1 listed', True, fl, fl and A['llama']['c2_rel_J']['pass_'] is False))
v = M['qwen3']['s0le6']['json_exact']['diff_pp']; chk.append(('K2 diff_pp json s0le6', -50.0, v, abs(v + 50) < 1e-9))
chk.append(('K2 c3_json fails s0le6', ['s0le6'], A['qwen3']['c3_json']['fails'], A['qwen3']['c3_json']['fails'] == ['s0le6']))
for c in ('c1_rank_gov', 'c1_rank_wiki'):
    e = A['llama'][c]; chk.append((f'K3 {c} identical / tau_b', (False, -1.0), (e['identical'], e['tau_b']),
                                   e['identical'] is False and abs(e['tau_b'] + 1) < 1e-9 and e['pass_'] is False))
vr = verdict_rows(S)
chk.append(('K123 score.py verdict / rows', ('hold', 'not met', 'not met'), (S['verdict'], vr),
            S['verdict'] == 'hold' and vr['qwen3'][0] == 'not met' and vr['llama'][0] == 'not met'))
fails = sorted(lv for lv, b in S['checks'][1]['by'].get('metric', {}).items() if b['value'] is not None and b['value'] < 1)
chk.append(('K123 score.py llama breakdown names the failing criteria', ['acceptance_c1_rank', 'acceptance_c2_rel_J'], fails,
            fails == ['acceptance_c1_rank', 'acceptance_c2_rel_J']))

M, A, done, S = case('K4', m_k4)
cov = A['llama']['coverage']
llama_any = any(v.get('pass_') for k, v in A['llama'].items() if isinstance(v, dict) and 'pass_' in v)
chk.append(('K4 llama incomplete: 1 missing row (b3_g32_t1/niah), all llama criteria fail, no finalize.done',
            (1, {'b3_g32_t1/niah': 1}, False, False), (cov['n_missing'], cov['missing_by_cfg_task'], llama_any, done),
            cov['n_missing'] == 1 and cov['missing_by_cfg_task'] == {'b3_g32_t1/niah': 1} and not llama_any and not done))
q0 = {k: v['pass_'] for k, v in A0['qwen3'].items() if isinstance(v, dict) and 'pass_' in v}
q4 = {k: v['pass_'] for k, v in A['qwen3'].items() if isinstance(v, dict) and 'pass_' in v}
chk.append(('K4 qwen3 complete, its criteria as in K0', True, A['qwen3']['complete'] and q4 == q0, A['qwen3']['complete'] and q4 == q0))
vr = verdict_rows(S)
chk.append(('K4 score.py rows: llama not met, value 0 on every llama unit', ('not met', 0.0), vr['llama'], vr['llama'] == ('not met', 0.0)))

M, A, done, S = case('K5', m_k5)
e = A['llama']['c1_rank_gov']
chk.append(('K5 tie in fake, broken in packed: identical / tau_b / pass', (False, None, False), (e['identical'], e['tau_b'], e['pass_']),
            e['identical'] is False and e['tau_b'] is None and e['pass_'] is False and e['rank_fake'] == [1, 1]))

K0c = {m: crit(A0, m) for m in A0}
M, A, done, S = case('K7', m_k7)
e = A['llama']['c1_rank_gov']; c4 = A['llama']['c4_no_error_nan']
chk.append(('K7 NaN packed J: c1_rank_gov unevaluable, names (b3_g32_t1, packed), fails',
            (True, [['b3_g32_t1', 'packed']], False), (e.get('unevaluable'), [x[:2] for x in e.get('nonfinite_mean_J', [])], e['pass_']),
            e.get('unevaluable') is True and [x[:2] for x in e['nonfinite_mean_J']] == [['b3_g32_t1', 'packed']] and e['pass_'] is False))
und = [tuple(x[:2]) for x in A['llama']['c2_rel_J']['undefined']]
chk.append(('K7 c2 fails, lists b3_g32_t1/gov undefined', (False, [('b3_g32_t1', 'gov')]), (A['llama']['c2_rel_J']['pass_'], und),
            A['llama']['c2_rel_J']['pass_'] is False and und == [('b3_g32_t1', 'gov')]))
chk.append(('K7 c4 fails naming b3_g32_t1', (False, ['b3_g32_t1']), (c4['pass_'], c4['failing_cfgs']),
            c4['pass_'] is False and c4['failing_cfgs'] == ['b3_g32_t1']))
oth = {k: v for k, v in crit(A, 'llama').items() if k not in ('c1_rank_gov', 'c2_rel_J', 'c4_no_error_nan')}
exp = {k: v for k, v in K0c['llama'].items() if k not in ('c1_rank_gov', 'c2_rel_J', 'c4_no_error_nan')}
chk.append(('K7 other llama criteria and qwen3 as in K0', True, oth == exp and crit(A, 'qwen3') == K0c['qwen3'],
            oth == exp and crit(A, 'qwen3') == K0c['qwen3']))
PU = [json.loads(l) for l in open(os.path.join(SE, 'K7', 'per_unit.jsonl'))]
v = [r['value'] for r in PU if r['metric'] == 'acceptance' and r['unit'] in ('llama/c1_rank_gov', 'llama/c4_no_error_nan', 'llama/c2_rel_J/gov/b3_g32_t1')]
chk.append(('K7 acceptance per-unit rows c1_rank_gov / c2 gov b3_g32_t1 / c4 = 0', [0.0, 0.0, 0.0], v, v == [0.0, 0.0, 0.0]))

M, A, done, S = case('K8', m_k8)
e = M['llama']['b2_g128_t1']['jsd_wt2']; und = [tuple(x[:2]) for x in A['llama']['c2_rel_J']['undefined']]
chk.append(('K8 fake J 0: rel_diff None, c2 fails listing (b2_g128_t1, wiki) undefined', (None, False, [('b2_g128_t1', 'wiki')]),
            (e['rel_diff'], A['llama']['c2_rel_J']['pass_'], und),
            e['rel_diff'] is None and A['llama']['c2_rel_J']['pass_'] is False and und == [('b2_g128_t1', 'wiki')]))
oth = {k: v for k, v in crit(A, 'llama').items() if k not in ('c2_rel_J', 'c1_rank_wiki')}
exp = {k: v for k, v in K0c['llama'].items() if k not in ('c2_rel_J', 'c1_rank_wiki')}
chk.append(('K8 other llama criteria (except c1_rank_wiki, whose fake order changed) and qwen3 as in K0', True,
            oth == exp and crit(A, 'qwen3') == K0c['qwen3'], oth == exp and crit(A, 'qwen3') == K0c['qwen3']))

M, A, done, S = case('K9', m_k9)
cq, cl = A['qwen3']['c4_no_error_nan'], A['llama']['c4_no_error_nan']
chk.append(('K9 sanity NaN: c4 fails, qwen3 names s0le6, llama names b2_g128_t1', (False, ['s0le6'], False, ['b2_g128_t1']),
            (cq['pass_'], cq['failing_cfgs'], cl['pass_'], cl['failing_cfgs']),
            cq['pass_'] is False and cq['failing_cfgs'] == ['s0le6'] and cl['pass_'] is False and cl['failing_cfgs'] == ['b2_g128_t1']))
ok9 = all({k: v for k, v in crit(A, m).items() if k != 'c4_no_error_nan'} == {k: v for k, v in K0c[m].items() if k != 'c4_no_error_nan'}
          for m in A)
chk.append(('K9 every other criterion as in K0', True, ok9, ok9))

M, A, done, S = case('K10', m_k10)
e = M['llama']['b3_g32_t1']['json_exact']; c3 = A['llama']['c3_json']; cov = A['llama']['coverage']
r3 = A['llama']['per_config'].get('b3_g32_t1', {}).get('c3_json', {})
chk.append(('K10 zero common json items: diff / diff_pp None, n_paired 0, c3_json fails b3_g32_t1 (no common items)',
            (None, None, 0, ['b3_g32_t1'], 'no common items'), (e.get('diff'), e.get('diff_pp'), e.get('n_paired'), c3['fails'], r3.get('undefined')),
            e.get('diff') is None and e.get('diff_pp') is None and e.get('n_paired') == 0 and c3['fails'] == ['b3_g32_t1']
            and r3.get('undefined') == 'no common items'))
llama_any = any(v.get('pass_') for k, v in A['llama'].items() if isinstance(v, dict) and 'pass_' in v)
chk.append(('K10 llama incomplete (2 missing rows, no_common_items b3_g32_t1/json), every llama criterion fails, no finalize.done; qwen3 as K0',
            (2, ['b3_g32_t1/json'], False, False, True), (cov['n_missing'], cov['no_common_items'], llama_any, done, crit(A, 'qwen3') == K0c['qwen3']),
            cov['n_missing'] == 2 and cov['no_common_items'] == ['b3_g32_t1/json'] and not llama_any and not done
            and crit(A, 'qwen3') == K0c['qwen3']))
bad = [(n, r) for n, r in STRICT if r is not True]
chk.append(('every case: all finalize outputs are strict JSON (no NaN / Infinity tokens)', [], bad, not bad))

for c in chk:
    print(json.dumps(dict(check=c[0], expected=c[1], actual=c[2], ok=bool(c[3]))))
print('KNOWN_ANSWER', 'PASS' if all(c[3] for c in chk) else 'FAIL')
shutil.rmtree(tmp)
