"""E-0187 stage-2 PRIMARY scorer (prereg_s2.md Addenda A + B, review 1222-0345 B1): the all-fresh paired set.
Joins the s2 outputs (ONLY the 88 fresh MATH rows, identified by the items_stage2.json fresh_math idx list AND meta.label == 'fresh') and the s2f
outputs (546 fresh generated Zebra, items_stage2_fresh.json) by arm (HX, Q9) and item id (rid); asserts exactly 634 paired items with both arms
present, identical prompt ids / seed / cap per pair, and gold equal to the frozen item files. Scoring = E-0169 score169 (as score187s2.py: math via
finalize87, zebra via tasks99 exact; capped = wrong), one subprocess per (arm, task).
PRIMARY: pooled paired accuracy difference Q9 - HX over the 634 pairs, item bootstrap 95 % CI (10,000 resamples, numpy default_rng(0), plain
(unstratified) item resampling; a fresh generator per interval, so every interval is reproducible on its own).
Guard (Addendum B): a task (math n=88, zebra n=546) FAILS iff its own 95 % CI upper bound < 0. PASS = pooled CI lower > 0 AND no task fails;
LOSS = pooled CI upper < 0; otherwise INCONCLUSIVE (a positive point estimate whose CI reaches 0 included). The pooled set is 546/634 = 86 % Zebra
(reported as such); MATH n=88 is flagged underpowered (half-width ~8-9 pp).
Secondary (descriptive): per task acc / cap / finished-wrong (d_acc = -d_cap - d_finished_wrong, each with its CI), discordant counts, MATH by
length bin, and sustained tok/s per arm and GPU type over the jobs whose rows enter (s2: only s2_00 (52 fresh MATH) and s2_01 (36) hold fresh rows;
s2f: all 7) plus the
per-job paired ratio Q9/HX of sustained tok/s (same spec, same GPU type) against the +10 % latency limit.
usage: score187fresh.py OUTDIR [--src DIR] [--items F] [--items-fresh F] [--score169 F] [--tok PATH|ids]
  defaults are the container paths; --score169 / --tok exist for the unit test (code/test_score187fresh.py) only."""
import sys, os, json, glob, subprocess, argparse
import numpy as np

N_MATH, N_ZEBRA = 88, 546
NB = 10000


def load_rows(src, pat):
    """{arm: {rid: row}} from SRC/<ARM>_<pat>_NN.jsonl; duplicate rid within an arm is an error"""
    rows, files = {}, {}
    for f in sorted(glob.glob(f'{src}/*_{pat}_[0-9][0-9].jsonl')):
        arm = os.path.basename(f).split('_')[0]
        assert arm in ('HX', 'Q9'), ('unexpected arm file', f)
        files.setdefault(arm, []).append(f)
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l); R = rows.setdefault(arm, {})
            assert r['rid'] not in R, ('duplicate row', arm, r['rid'], f)
            assert r['meta'].get('arm') in (None, arm), ('row arm != file arm', f, r['rid'], r['meta'].get('arm'))
            R[r['rid']] = r
    return rows, files


def select(items, items_fresh, s2, s2f):
    """the 634 fresh pairs: {rid: (task, idx)}; asserts the exact sets in both arms"""
    fm = {int(x['idx']): x for x in items['fresh_math']}; fz = {int(x['idx']): x for x in items_fresh['fresh_zebra']}
    assert len(fm) == N_MATH and items['fresh_math_n'] == N_MATH, ('fresh MATH list', len(fm))
    assert len(fz) == N_ZEBRA and items_fresh['fresh_zebra_n'] == N_ZEBRA and items_fresh['all_checks'], ('fresh Zebra list', len(fz))
    want = {f's2m{i}': ('math', i) for i in fm}; want.update({f's2fz{i}': ('zebra', i) for i in fz})
    assert len(want) == N_MATH + N_ZEBRA
    pick = {}
    for arm in ('HX', 'Q9'):
        got = {}
        for rid, r in s2.get(arm, {}).items():                 # s2: fresh MATH only (labels AND the frozen idx list must agree)
            m = r['meta']; is_f = m.get('label') == 'fresh'
            in_list = m.get('task') == 'math' and int(m['idx']) in fm
            assert is_f == in_list, ('s2 label vs items_stage2 fresh_math list disagree', arm, rid, m.get('label'), m.get('task'))
            if is_f: got[rid] = r
        for rid, r in s2f.get(arm, {}).items():
            m = r['meta']; assert m.get('label') == 'fresh' and m.get('task') == 'zebra' and int(m['idx']) in fz, ('s2f row not a fresh Zebra item', arm, rid)
            assert rid not in got, ('rid in both s2 and s2f', rid); got[rid] = r
        miss = sorted(set(want) - set(got)); extra = sorted(set(got) - set(want))
        assert not miss and not extra, (f'{arm}: fresh set incomplete or foreign', dict(n=len(got), missing=miss[:20], n_missing=len(miss), extra=extra[:20]))
        pick[arm] = got
    for rid, (task, idx) in want.items():
        h, q = pick['HX'][rid], pick['Q9'][rid]; src = fm[idx] if task == 'math' else fz[idx]
        assert h['prompt_ids'] == q['prompt_ids'] and h['seed'] == q['seed'] and h['n_end'] == q['n_end'], ('pair rows differ in prompt/seed/cap', rid)
        assert h['meta']['gold'] == q['meta']['gold'] == src['gold'], ('gold differs from the frozen item file', rid)
        assert int(h['seed']) == 162001 + idx, ('seed rule', rid, h['seed'])
    n_pairs = len(want); assert n_pairs == 634, n_pairs
    return want, pick


def score(pick, want, od, score169, tok):
    """(arm, rid) -> (value, hit_cap) through score169 (hit_cap = not stopped, as score187s2.py)"""
    if tok == 'ids': dec = lambda g: ' '.join(map(str, g))           # unit test only
    else:
        from transformers import AutoTokenizer
        T = AutoTokenizer.from_pretrained(tok); dec = lambda g: T.decode(g, skip_special_tokens=False)
    sc = {}
    for arm in ('HX', 'Q9'):
        for task in ('math', 'zebra'):
            L = []
            for rid, (t, idx) in sorted(want.items()):
                if t != task: continue
                r = pick[arm][rid]; g = r['gen']; m = r['meta']
                L.append(dict(model='hybrid', bench=task, task=task, arm=arm, seed=r['seed'], id=rid, idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not r['stopped'],
                              prompt_len=len(r['prompt_ids']), n_tokens=len(g), n_gen=len(g), text=dec(g)))
            fn = f'{od}/rows_{arm}_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); pu = f'{od}/pu_{arm}_{task}.jsonl'
            subprocess.run([sys.executable, score169, fn, '--task', task, '--out', pu], check=True)
            n = 0
            for l in open(pu):
                u = json.loads(l); assert (arm, u['id']) not in sc; sc[(arm, u['id'])] = (float(u['value']), bool(u['hit_cap'])); n += 1
            assert n == len(L), ('scorer dropped rows', arm, task, n, len(L))
    return sc


def ci(d):
    d = np.asarray(d, float); rng = np.random.default_rng(0); b = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return dict(m=float(d.mean()) * 100, lo=float(np.percentile(b, 2.5)) * 100, hi=float(np.percentile(b, 97.5)) * 100, n=int(len(d)))


def analyse(want, pick, sc):
    out = dict(by={})
    scopes = [('pooled', lambda t, r: True), ('math', lambda t, r: t == 'math'), ('zebra', lambda t, r: t == 'zebra')]
    bins = sorted({str(pick['HX'][rid]['meta'].get('bin')) for rid, (t, _) in want.items() if t == 'math'})
    scopes += [(f'math_bin_{b}', (lambda bb: lambda t, r: t == 'math' and str(r['meta'].get('bin')) == bb)(b)) for b in bins]
    for name, sel in scopes:
        ids = sorted(rid for rid, (t, _) in want.items() if sel(t, pick['HX'][rid]))
        if not ids: continue
        z = {}
        for arm in ('HX', 'Q9'):
            acc = np.array([sc[(arm, i)][0] for i in ids]); cap = np.array([float(sc[(arm, i)][1]) for i in ids]); z[arm] = (acc, cap, 1 - acc - cap)
        assert all(((z[a][0] == 0) | (z[a][1] == 0)).all() for a in z), 'a capped row scored correct'
        out['by'][name] = dict(n=len(ids), acc_HX=float(z['HX'][0].mean() * 100), acc_Q9=float(z['Q9'][0].mean() * 100), d_acc_pp=ci(z['Q9'][0] - z['HX'][0]),
                               cap_HX=float(z['HX'][1].mean() * 100), cap_Q9=float(z['Q9'][1].mean() * 100), d_cap_pp=ci(z['Q9'][1] - z['HX'][1]),
                               fw_HX=float(z['HX'][2].mean() * 100), fw_Q9=float(z['Q9'][2].mean() * 100), d_finished_wrong_pp=ci(z['Q9'][2] - z['HX'][2]),
                               discordant=dict(Q9_only=int(((z['Q9'][0] > 0.5) & (z['HX'][0] < 0.5)).sum()), HX_only=int(((z['HX'][0] > 0.5) & (z['Q9'][0] < 0.5)).sum())))
    P = out['by']['pooled']['d_acc_pp']; guard = {t: bool(out['by'][t]['d_acc_pp']['hi'] < 0) for t in ('math', 'zebra')}
    out['verdict'] = 'PASS' if (P['lo'] > 0 and not any(guard.values())) else ('LOSS' if P['hi'] < 0 else 'INCONCLUSIVE')
    out['verdict_detail'] = dict(pooled_m=P['m'], pooled_lo=P['lo'], pooled_hi=P['hi'], task_guard_failed=guard, n_pairs=len(want),
                                 zebra_share=N_ZEBRA / (N_MATH + N_ZEBRA), note='pooled verdict is 86 % Zebra; MATH n=88 underpowered (half-width ~8-9 pp)')
    return out


def throughput(files):
    """per arm and GPU: tokens / decode wall and sustained (>= 90 % live) tok/s; per job pair (same spec tag): Q9 / HX sustained ratio"""
    thr, per_job = {}, {}
    for arm, fl in files.items():
        for f in fl:
            fi = f + '.info.json'
            if not os.path.exists(fi): continue
            z = json.load(open(fi)); tag = os.path.basename(f)[len(arm) + 1:-len('.jsonl')]
            t = thr.setdefault(f"{arm}|{z.get('gpu')}", dict(tokens=0, wall=0.0, sus_tok=0, sus_sec=0.0, jobs=0))
            t['tokens'] += z['tokens']; t['wall'] += z['decode_wall']; t['jobs'] += 1; st = ss = 0
            for w in z.get('tok_s_windows', []):
                if w['live'] >= 0.9 * z['rows']: t['sus_tok'] += w['tokens']; t['sus_sec'] += w['sec']; st += w['tokens']; ss += w['sec']
            per_job.setdefault(tag, {})[arm] = dict(gpu=z.get('gpu'), sus=st / ss if ss else None, overall=z['tokens'] / z['decode_wall'] if z['decode_wall'] else None)
    for t in thr.values():
        t['tok_s_overall'] = t['tokens'] / t['wall'] if t['wall'] else None; t['tok_s_sustained_90live'] = t['sus_tok'] / t['sus_sec'] if t['sus_sec'] else None
    ratios = {}
    for tag, d in sorted(per_job.items()):
        if 'HX' in d and 'Q9' in d and d['HX']['gpu'] == d['Q9']['gpu'] and d['HX']['sus'] and d['Q9']['sus']:
            ratios[tag] = dict(gpu=d['HX']['gpu'], q9_over_hx_sustained=d['Q9']['sus'] / d['HX']['sus'], q9_over_hx_overall=d['Q9']['overall'] / d['HX']['overall'])
    r = [v['q9_over_hx_sustained'] for v in ratios.values()]
    return dict(by_arm_gpu=thr, per_job_pair=ratios, median_q9_over_hx_sustained=float(np.median(r)) if r else None,
                latency_limit_note='deployment claim needs Q9 sustained tok/s >= HX / 1.10 (plan v2 +10 % limit), i.e. ratio >= 0.909')


def main():
    p = argparse.ArgumentParser(); p.add_argument('outdir')
    p.add_argument('--src', default='/SSD/actquant_rloop/E-0187/out/s2')
    p.add_argument('--items', default='/SSD/actquant_rloop/E-0187/results/items_stage2.json')
    p.add_argument('--items-fresh', default='/SSD/actquant_rloop/E-0187/results/items_stage2_fresh.json')
    p.add_argument('--score169', default='/SSD/actquant_rloop/E-0169/p3/score169.py')
    p.add_argument('--tok', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
    a = p.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    s2, f2 = load_rows(a.src, 's2'); s2f, f2f = load_rows(a.src, 's2f')
    want, pick = select(json.load(open(a.items)), json.load(open(a.items_fresh)), s2, s2f)
    sc = score(pick, want, a.outdir, a.score169, a.tok)
    out = analyse(want, pick, sc)
    out['inputs'] = dict(src=a.src, s2_files={k: len(v) for k, v in f2.items()}, s2f_files={k: len(v) for k, v in f2f.items()}, n_pairs=len(want),
                         n_math=sum(t == 'math' for t, _ in want.values()), n_zebra=sum(t == 'zebra' for t, _ in want.values()),
                         bootstrap=dict(resamples=NB, rng='numpy default_rng(0) per interval', kind='plain item resampling over pairs'))
    jf = {arm: [f for f in f2.get(arm, []) if any(r['meta'].get('label') == 'fresh' for r in map(json.loads, filter(str.strip, open(f))))] + f2f.get(arm, [])
          for arm in ('HX', 'Q9')}
    out['throughput'] = throughput(jf)
    json.dump(out, open(f'{a.outdir}/stage2_fresh.json', 'w'), indent=1)
    print(json.dumps(dict(verdict=out['verdict'], detail=out['verdict_detail'], by={k: v['d_acc_pp'] for k, v in out['by'].items()},
                          tput=out['throughput']['median_q9_over_hx_sustained']), indent=1))


if __name__ == '__main__': main()
