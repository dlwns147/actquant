"""E-0093 step 15: pass / fail of an accept93pg run (smoke gate of lane93pg.sh) + smoke.md (expected / actual / tolerance).
  python check93pg.py <dir with pg_summary.json> [unit_gpu.json] [--md <smoke.md>]   exit 0 = pass"""
import json, sys
d = json.load(open(sys.argv[1] + '/pg_summary.json')); u = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[2].endswith('.json') else None
md = sys.argv[sys.argv.index('--md') + 1] if '--md' in sys.argv else None
rows = []
def row(name, exp, act, tol, ok): rows.append((name, exp, act, tol, bool(ok)))
if u: row('unit: _attn_pg vs sp3 kernel (arena strides, phase gate), GPU', 'pass', u.get('pass'), 'bitwise', u.get('pass'))
ka = d.get('known_answer_static_vs_sw', [])
row('known answer: pg with s >= L vs engine93sw, w4kv4, forced, B 1', 'bitwise all steps', [(x['test'], x['bitwise'], x['first_diff']) for x in ka], 'bitwise', ka and all(x['bitwise'] for x in ka))
for S, st in d.get('storage', {}).items():
    ok = st['k_maxabs'] == 0 and st['v_maxabs'] == 0 and (st['k_exact_min'] or 0) >= 0.9999 and (st['v_exact_min'] or 0) >= 0.9999 \
        and all(st[k] is not None for k in ('k_exact_requant_min', 'v_exact_requant_min', 'k_exact_after_min', 'v_exact_after_min'))   # coverage: K / V both re-quantized and quantized after the switch
    row(f'(a) stored KV2 vs fake requant + later KV2, s = {S}', 'max |diff| 0', dict(k_maxabs=st['k_maxabs'], v_maxabs=st['v_maxabs'], k_exact_min=st['k_exact_min'], v_exact_min=st['v_exact_min'],
        k_req=st['k_exact_requant_min'], v_req=st['v_exact_requant_min'], k_after=st['k_exact_after_min'], v_after=st['v_exact_after_min'], switched=st['n_switched']), '0 (exact)', ok)
for k, v in d.get('cmp', {}).items():
    row(f'(b) {k}', 'bitwise', [(x['test'], x['n_diff_steps']) for x in v['per_prompt']], 'bitwise', v['all_bitwise'])
nan = sum(x['nan_steps'] for x in d.get('packed_vs_fake', []))
row('NaN steps in packed logits (B 1)', 0, nan, 0, nan == 0)
ok = all(r[4] for r in rows) and bool(d.get('cmp'))
txt = ['| check | expected | actual | tolerance | pass |', '|---|---|---|---|---|'] + [f'| {a} | {b} | {c} | {t} | {o} |' for a, b, c, t, o in rows]
txt += ['', f'gaps (test, pre-switch max/median, post-switch max/median, argmax agree pre / post): ' + json.dumps([(x['test'], x['pre_switch_max_median'], x['post_switch_max_median'], x['argmax_agree_pre'], x['argmax_agree_post']) for x in d.get('packed_vs_fake', [])]),
        f'switches per B: ' + json.dumps({k: len(v) for k, v in d.get('switches', {}).items()}), f'OVERALL: {"PASS" if ok else "FAIL"}']
print('\n'.join(txt))
if md:
    open(md, 'w').write(f"# E-0093 step 15 smoke (accept93pg on {sys.argv[1]})\n\nparams: p {d['p']}, L {d['L']}, S {d['S']}, Sa {d['Sa']}, M {d['M']}, ntok {d['ntok']}, prompts {d['test_prompt_lens']}\n\n" + '\n'.join(txt) + '\n')
sys.exit(0 if ok else 1)
