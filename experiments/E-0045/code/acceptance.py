"""E-0045 acceptance: every prereg acceptance quantity from the regress_b.py outputs (+ results/check/*.json).
  python3 code/acceptance.py <experiment dir> <results subdir: results | results/smoke> <raw subdir: regress | .>
Reads <res>/<raw>/<stack>_<gpu>_<model>[_<cfg>]/ {F.npz, F_json.jsonl, C_<cfg>.npz, C_<cfg>_json.jsonl, info.json}.
Writes <res>/per_unit.jsonl, <res>/metrics.json, <res>/acceptance.json, <res>/breakdown.md, and prints the run dirs used.
Pairs: stack = old@L40S vs new@L40S (old = reference); gpu = new@L40S vs new@RTXPro6000 (L40S = reference).
Tolerances (prereg): FP16 top-1 agreement >= 99.5 % of scored tokens and mean |d log p(top-1)| <= 0.01; per config and dataset
|JSD_b - JSD_a| / JSD_a <= 2 %; Qwen3 4-config JSD ranking identical per dataset; json_kv greedy outputs identical on >= 90 %
of prompts and exact-match counts within 1."""
import glob, json, os, re, sys
import numpy as np

ED, RES, RAW = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else 'regress')
R = os.path.join(ED, RES); RAWD = os.path.join(R, RAW)
PAT = re.compile(r'^(old|new)_([A-Za-z0-9-]+?)_(qwen3|llama)(?:_(.+))?$')
F, FJ, C, CJ, INFO, USED = {}, {}, {}, {}, {}, []


def jl(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


for d in sorted(glob.glob(os.path.join(RAWD, '*'))):
    m = PAT.match(os.path.basename(d))
    if not m or not os.path.isdir(d):
        continue
    st, g, mo, _ = m.groups(); k = (st, g, mo); used = False
    if os.path.exists(os.path.join(d, 'F.npz')):
        F[k] = dict(np.load(os.path.join(d, 'F.npz'))); FJ[k] = jl(os.path.join(d, 'F_json.jsonl')); used = True
    for p in glob.glob(os.path.join(d, 'C_*.npz')):
        c = os.path.basename(p)[2:-4]
        C[k + (c,)] = dict(np.load(p)); CJ[k + (c,)] = jl(os.path.join(d, f'C_{c}_json.jsonl')); used = True
    if os.path.exists(os.path.join(d, 'info.json')):
        INFO[os.path.basename(d)] = json.load(open(os.path.join(d, 'info.json')))
    if used:
        USED.append(os.path.basename(d))

# ---------------- per_unit.jsonl ----------------
PU = []
for (st, g, mo), f in F.items():
    for kind in ('wiki', 'gov'):
        for w in range(f[f'{kind}_lp1'].shape[0]):
            by = dict(stack=st, gpu=g, model=mo, cfg='fp16', dataset=kind)
            PU.append(dict(metric='fp_lp1', group=f'{st}@{g}/{mo}/fp16', unit=f'{kind}_{w:02d}', value=float(f[f'{kind}_lp1'][w].mean()), by=by))
    for r in FJ[(st, g, mo)]:
        PU.append(dict(metric='json_exact', group=f'{st}@{g}/{mo}/fp16', unit=r['unit'], value=float(r['exact']),
                       by=dict(stack=st, gpu=g, model=mo, cfg='fp16', dataset='json_kv')))
for (st, g, mo, c), x in C.items():
    for kind in ('wiki', 'gov'):
        for w in range(x[f'{kind}_jsd'].shape[0]):
            PU.append(dict(metric='jsd', group=f'{st}@{g}/{mo}/{c}', unit=f'{kind}_{w:02d}', value=float(x[f'{kind}_jsd'][w].mean()),
                           by=dict(stack=st, gpu=g, model=mo, cfg=c, dataset=kind)))
    for r in CJ[(st, g, mo, c)]:
        PU.append(dict(metric='json_exact', group=f'{st}@{g}/{mo}/{c}', unit=r['unit'], value=float(r['exact']),
                       by=dict(stack=st, gpu=g, model=mo, cfg=c, dataset='json_kv')))
with open(os.path.join(R, 'per_unit.jsonl'), 'w') as fh:
    for p in PU: fh.write(json.dumps(p) + '\n')


# ---------------- pair comparisons ----------------
def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))


def json_cmp(ra, rb):
    ia = {r['unit']: r for r in ra}; ib = {r['unit']: r for r in rb}; us = sorted(set(ia) & set(ib))
    same = [ia[u]['gen_ids'] == ib[u]['gen_ids'] for u in us]
    div = []
    for u in us:
        fd = first_diff(ia[u]['gen_ids'], ib[u]['gen_ids'])
        if fd is not None:
            div.append(dict(unit=u, first_diff_token=fd, ref_margin_at=ia[u]['margin'][fd] if fd < len(ia[u]['margin']) else None,
                            ref_exact=ia[u]['exact'], new_exact=ib[u]['exact'], ref_text=ia[u]['text'][:120], new_text=ib[u]['text'][:120]))
    ea, eb = sum(ia[u]['exact'] for u in us), sum(ib[u]['exact'] for u in us)
    n = len(us)
    return dict(n=n, identical=int(sum(same)), identical_frac=(sum(same) / n if n else None), exact_ref=int(ea), exact_new=int(eb),
                identical_ok=(sum(same) >= 0.9 * n) if n else None, exact_ok=(abs(ea - eb) <= 1) if n else None, divergences=div)


def fp_cmp(fa, fb):
    out, ta, tb, la, lb = {}, [], [], [], []
    for kind in ('wiki', 'gov'):
        n = min(fa[f'{kind}_top1'].shape[0], fb[f'{kind}_top1'].shape[0])
        a1, b1 = fa[f'{kind}_top1'][:n].ravel(), fb[f'{kind}_top1'][:n].ravel()
        al, bl = fa[f'{kind}_lp1'][:n].ravel(), fb[f'{kind}_lp1'][:n].ravel()
        am = fa[f'{kind}_margin'][:n].ravel()
        dis = a1 != b1
        out[kind] = dict(n_tokens=int(a1.size), top1_agree=float(1 - dis.mean()), mean_abs_dlogp=float(np.abs(al - bl).mean()),
                         max_abs_dlogp=float(np.abs(al - bl).max()), ref_margin_at_disagree_median=(float(np.median(am[dis])) if dis.any() else None),
                         per_window_top1_agree=[float(1 - (fa[f'{kind}_top1'][w] != fb[f'{kind}_top1'][w]).mean()) for w in range(n)])
        ta.append(a1); tb.append(b1); la.append(al); lb.append(bl)
    a1, b1, al, bl = map(np.concatenate, (ta, tb, la, lb))
    out['all'] = dict(n_tokens=int(a1.size), top1_agree=float((a1 == b1).mean()), mean_abs_dlogp=float(np.abs(al - bl).mean()))
    out['all']['ok'] = bool(out['all']['top1_agree'] >= 0.995 and out['all']['mean_abs_dlogp'] <= 0.01)
    return out


def cfg_cmp(xa, xb):
    out = {}
    for kind in ('wiki', 'gov'):
        n = min(xa[f'{kind}_jsd'].shape[0], xb[f'{kind}_jsd'].shape[0])
        ja, jb = xa[f'{kind}_jsd'][:n], xb[f'{kind}_jsd'][:n]
        JA, JB = float(ja.mean()), float(jb.mean())
        rw = np.abs(jb.mean(1) - ja.mean(1)) / ja.mean(1)
        out[kind] = dict(n_windows=int(n), jsd_ref=JA, jsd_new=JB, rel_diff=abs(JB - JA) / JA, ok=bool(abs(JB - JA) / JA <= 0.02),
                         per_window_rel_diff_median=float(np.median(rw)), per_window_rel_diff_max=float(rw.max()),
                         top1_agree_cfg=float((xa[f'{kind}_top1'][:n] == xb[f'{kind}_top1'][:n]).mean()),
                         mean_abs_dlogp_cfg=float(np.abs(xa[f'{kind}_lp1'][:n] - xb[f'{kind}_lp1'][:n]).mean()))
    return out


PAIRS = {'stack_old_vs_new@L40S': (('old', 'L40S'), ('new', 'L40S')), 'gpu_L40S_vs_RTXPro6000@new': (('new', 'L40S'), ('new', 'RTXPro6000'))}
ACC = dict(runs=USED, pairs={}, image={})
for pn, (ra, rb) in PAIRS.items():
    P = {}
    for mo in ('qwen3', 'llama'):
        ka, kb = ra + (mo,), rb + (mo,)
        e = {}
        if ka in F and kb in F:
            e['fp16'] = fp_cmp(F[ka], F[kb]); e['fp16_json'] = json_cmp(FJ[ka], FJ[kb])
        cf = sorted({k[3] for k in C if k[:3] == ka} & {k[3] for k in C if k[:3] == kb})
        for c in cf:
            e[c] = cfg_cmp(C[ka + (c,)], C[kb + (c,)]); e[c]['json'] = json_cmp(CJ[ka + (c,)], CJ[kb + (c,)])
        if mo == 'qwen3' and len(cf) >= 2:
            e['ranking'] = {}
            for kind in ('wiki', 'gov'):
                oa = sorted(cf, key=lambda c: e[c][kind]['jsd_ref']); ob = sorted(cf, key=lambda c: e[c][kind]['jsd_new'])
                e['ranking'][kind] = dict(ref=oa, new=ob, identical=oa == ob, n_cfgs=len(cf))
        if e:
            P[mo] = e
    if P:
        ACC['pairs'][pn] = P
for p in sorted(glob.glob(os.path.join(ED, 'results', 'check', '*.json'))):
    r = json.load(open(p))
    ACC['image'][os.path.basename(p)[:-5]] = dict(pass_=r.get('pass'), failed=[n for n in r.get('required', []) if not r['checks'].get(n, {}).get('ok')],
                                                  gpu=r.get('env', {}).get('gpu') if isinstance(r.get('env'), dict) else None)
ACC['info'] = INFO
json.dump(ACC, open(os.path.join(R, 'acceptance.json'), 'w'), indent=1, default=str)

# ---------------- metrics.json (flat) ----------------
MET = {}
for pn, P in ACC['pairs'].items():
    for mo, e in P.items():
        if 'fp16' in e:
            MET[f'{pn}/{mo}/fp16/top1_agree'] = e['fp16']['all']['top1_agree']; MET[f'{pn}/{mo}/fp16/mean_abs_dlogp'] = e['fp16']['all']['mean_abs_dlogp']
            MET[f'{pn}/{mo}/fp16/json_identical_frac'] = e['fp16_json']['identical_frac']
        for c, v in e.items():
            if c in ('fp16', 'fp16_json', 'ranking'): continue
            for kind in ('wiki', 'gov'):
                MET[f'{pn}/{mo}/{c}/{kind}/jsd_rel_diff'] = v[kind]['rel_diff']
            MET[f'{pn}/{mo}/{c}/json_identical_frac'] = v['json']['identical_frac']
            MET[f'{pn}/{mo}/{c}/json_exact_diff'] = v['json']['exact_new'] - v['json']['exact_ref']
        for kind, rk in e.get('ranking', {}).items():
            MET[f'{pn}/{mo}/ranking/{kind}/identical'] = float(rk['identical'])
json.dump(MET, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)

# ---------------- breakdown.md ----------------
L = [f'Runs used: {", ".join(USED) or "none"}.', '']
if ACC['image']:
    L += ['Image check per GPU type (results/check): ' + '; '.join(f'{t}: {"pass" if v["pass_"] else "FAIL " + ",".join(v["failed"])}' for t, v in ACC['image'].items()), '']
for pn, P in ACC['pairs'].items():
    L += [f'### {pn} (reference = first arm)', '']
    for mo, e in P.items():
        if 'fp16' in e:
            fp = e['fp16']
            L += [f'- {mo} FP16: top-1 agree all {fp["all"]["top1_agree"]:.5f} (wiki {fp["wiki"]["top1_agree"]:.5f}, gov {fp["gov"]["top1_agree"]:.5f}); '
                  f'mean |Δ log p(top-1)| all {fp["all"]["mean_abs_dlogp"]:.5f} (wiki {fp["wiki"]["mean_abs_dlogp"]:.5f}, gov {fp["gov"]["mean_abs_dlogp"]:.5f}); '
                  f'median ref margin at disagreements wiki {fp["wiki"]["ref_margin_at_disagree_median"]}, gov {fp["gov"]["ref_margin_at_disagree_median"]}; '
                  f'{"PASS" if fp["all"]["ok"] else "FAIL"}; json_kv identical {e["fp16_json"]["identical"]}/{e["fp16_json"]["n"]}, exact {e["fp16_json"]["exact_ref"]} vs {e["fp16_json"]["exact_new"]}']
        L += ['', f'| {mo} config | dataset | JSD ref | JSD new | rel diff | ok (≤2%) | per-window rel diff median / max | top-1 agree (cfg) | json identical | exact ref / new |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for c, v in e.items():
            if c in ('fp16', 'fp16_json', 'ranking'): continue
            for kind in ('wiki', 'gov'):
                k = v[kind]
                L.append(f'| {c} | {kind} | {k["jsd_ref"]:.6f} | {k["jsd_new"]:.6f} | {100 * k["rel_diff"]:.2f}% | {k["ok"]} | {100 * k["per_window_rel_diff_median"]:.2f}% / {100 * k["per_window_rel_diff_max"]:.2f}% | '
                         f'{k["top1_agree_cfg"]:.5f} | {v["json"]["identical"]}/{v["json"]["n"]} | {v["json"]["exact_ref"]} / {v["json"]["exact_new"]} |')
        for kind, rk in e.get('ranking', {}).items():
            L.append(f'\n- {mo} ranking by JSD ({kind}, {rk["n_cfgs"]} configs): ref {rk["ref"]} / new {rk["new"]} -> identical {rk["identical"]}')
        divs = [(c, d) for c, v in e.items() if isinstance(v, dict) and 'json' in v for d in v['json']['divergences']] + \
               [('fp16', d) for d in e.get('fp16_json', {}).get('divergences', [])]
        if divs:
            L += ['', f'- {mo} json_kv divergences (config, prompt, first differing token, ref top1-top2 margin there, exact ref->new, texts):']
            for c, d in divs[:12]:
                L.append(f'  - {c} {d["unit"]}: token {d["first_diff_token"]}, margin {d["ref_margin_at"]}, exact {d["ref_exact"]}->{d["new_exact"]}; ref "{d["ref_text"]}" / new "{d["new_text"]}"')
        L.append('')
open(os.path.join(R, 'breakdown.md'), 'w').write('\n'.join(L) + '\n')
print('RUNS ' + ' '.join(USED))
