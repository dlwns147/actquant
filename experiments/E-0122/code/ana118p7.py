"""E-0118 p7 tables from scored rows (score118p7 per_unit.jsonl) + timing records.
  python3 ana118p7.py <per_unit.jsonl> <rows dir> <out.json>   -> markdown on stdout
Rows are keyed (arm, M, L); A0 has M = 0. Paired differences per item: arm - PK (same M, L) and arm - A0 (same L); SE = sd / sqrt(n) over items
(overall: over all items of all tasks). Token identity: generated ids equal to PK's (same M, L) / A0's (same L)."""
import collections, glob, json, math, sys

ORDER = ['A0', 'PK', 'S-9', 'S20', 'S30', 'ALL16']


def se(v):
    n = len(v)
    if n < 2: return 0.0
    m = sum(v) / n; return math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)


def main(pu, rows_dir, out):
    R = collections.defaultdict(dict)                                    # (arm, M, L) -> id -> row
    for l in open(pu):
        r = json.loads(l)
        R[(r['arm'], int(round(r.get('M', 0) / 1e6)), r['L'])][r['id']] = r
    ids_gen = {}
    for fn in glob.glob(f'{rows_dir}/*.jsonl'):
        if 'timing_' in fn or 'per_unit' in fn: continue
        for l in open(fn):
            r = json.loads(l); ids_gen[(r['arm'], int(round(r.get('M', 0) / 1e6)), r['L'], r['id'])] = r['gen_ids']
    TM = collections.defaultdict(list)
    for fn in glob.glob(f'{rows_dir}/timing_*.jsonl'):
        for l in open(fn):
            t = json.loads(l); TM[(t['arm'], int(t['M'] or 0))].append(t)
    tasks = sorted({r['task'] for d in R.values() for r in d.values()}, key=lambda t: ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2'].index(t) if t in ('ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2') else 9)
    Ls = sorted({k[2] for k in R}, key=lambda s: int(s[:-1]))
    keys = sorted(R, key=lambda k: (int(k[2][:-1]), k[1], ORDER.index(k[0]) if k[0] in ORDER else 99))
    J = dict(cells=[], diffs=[], tok=[], timing=[])
    print('### accuracy (%)\n')
    print('| len | M | arm | n | all | ' + ' | '.join(t[3:] for t in tasks) + ' | rows evicting | evicted prompt tokens mean / max | width @P | hit cap | preempted |')
    print('|---|---|---|---|---|' + '---|' * len(tasks) + '---|---|---|---|---|')
    for k in keys:
        d = R[k]; rs = list(d.values()); acc = {t: [r['score'] for r in rs if r['task'] == t] for t in tasks}
        allv = [r['score'] for r in rs]; ev = [r.get('evicted_prompt', 0) for r in rs]; nev = sum(e > 0 for e in ev)
        w = sorted({r.get('width_prompt_end', 16) for r in rs})
        c = dict(arm=k[0], M=k[1], L=k[2], n=len(rs), all=100 * sum(allv) / len(allv), per_task={t: (100 * sum(v) / len(v) if v else None) for t, v in acc.items()},
                 rows_evicting=nev, ev_mean=(sum(ev) / nev if nev else 0), ev_max=max(ev), width=w, hit_cap=sum(r['hit_cap'] for r in rs),
                 preempted=sum(r['preempted'] > 0 for r in rs))
        J['cells'].append(c)
        print(f"| {k[2]} | {k[1] or '-'} | {k[0]} | {len(rs)} | {c['all']:.1f} | " + ' | '.join(f"{c['per_task'][t]:.1f}" if c['per_task'][t] is not None else '-' for t in tasks)
              + f" | {nev}/{len(rs)} | {c['ev_mean']:,.0f} / {c['ev_max']:,} | {','.join(map(str, w))} | {c['hit_cap']} | {c['preempted']} |")
    for ref in ('PK', 'A0'):
        print(f'\n### paired difference arm - {ref} (pt, SE over items in parentheses)\n')
        print('| len | M | arm | all (SE) | ' + ' | '.join(f'{t[3:]} (SE)' for t in tasks) + f' | items arm>{ref} / {ref}>arm |')
        print('|---|---|---|---|' + '---|' * len(tasks) + '---|')
        for k in keys:
            if k[0] in (ref, 'A0'): continue
            rk = (ref, k[1], k[2]) if ref == 'PK' else ('A0', 0, k[2])
            if rk not in R: continue
            a, b = R[k], R[rk]; ids = sorted(set(a) & set(b))
            dv = [a[i]['score'] - b[i]['score'] for i in ids]
            pt = {t: [a[i]['score'] - b[i]['score'] for i in ids if a[i]['task'] == t] for t in tasks}
            up = sum(x > 0 for x in dv); dn = sum(x < 0 for x in dv)
            J['diffs'].append(dict(ref=ref, arm=k[0], M=k[1], L=k[2], n=len(ids), all=100 * sum(dv) / len(dv), all_se=100 * se(dv),
                                   per_task={t: (100 * sum(v) / len(v), 100 * se(v)) for t, v in pt.items() if v}, up=up, down=dn))
            print(f"| {k[2]} | {k[1]} | {k[0]} | {100 * sum(dv) / len(dv):+.1f} ({100 * se(dv):.1f}) | "
                  + ' | '.join(f"{100 * sum(v) / len(v):+.1f} ({100 * se(v):.1f})" if v else '-' for v in pt.values()) + f' | {up} / {dn} |')
    print('\n### token identity (rows whose generated ids equal the reference row)\n')
    print('| len | M | arm | = PK (same M) | = A0 | ' + ' | '.join(f'{t[3:]} =PK' for t in tasks) + ' |')
    print('|---|---|---|---|---|' + '---|' * len(tasks))
    for k in keys:
        if k[0] == 'A0': continue
        d = R[k]; ids = sorted(d)
        eqp = [ids_gen.get(('PK', k[1], k[2], i)) is not None and ids_gen.get((k[0], k[1], k[2], i)) == ids_gen.get(('PK', k[1], k[2], i)) for i in ids]
        eqa = [ids_gen.get(('A0', 0, k[2], i)) is not None and ids_gen.get((k[0], k[1], k[2], i)) == ids_gen.get(('A0', 0, k[2], i)) for i in ids]
        pt = {t: sum(e for e, i in zip(eqp, ids) if d[i]['task'] == t) for t in tasks}
        J['tok'].append(dict(arm=k[0], M=k[1], L=k[2], n=len(ids), eq_pk=sum(eqp), eq_a0=sum(eqa), per_task_pk=pt))
        print(f"| {k[2]} | {k[1]} | {k[0]} | {'-' if k[0] == 'PK' else sum(eqp)} / {len(ids)} | {sum(eqa)} / {len(ids)} | "
              + ' | '.join('-' if k[0] == 'PK' else str(v) for v in pt.values()) + ' |')
    print('\n### timing (per job: wall input tok/s; prefill tok/s = prompt tokens / wall time of the engine steps that ran a prefill; GPU peak above init)\n')
    print('| arm | M | cells | rows | wall s | input tok/s (wall) | prefill tok/s | GPU peak above init (GiB) | GPU |')
    print('|---|---|---|---|---|---|---|---|---|')
    for (arm, M), ts in sorted(TM.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][1])):
        for t in ts:
            L = sorted({c.split('@')[1] for c in t['cells'].split(',')})
            J['timing'].append(dict(arm=arm, M=M, L=L, rows=t['finished'], sec=t['sec'], tok_s=t['in_tokens'] / t['sec'], prefill_tok_s=t['prefill_tok_s'],
                                    peak_gib=t['gpu_peak_extra'] / 2 ** 30, gpu=t['gpu'], tag=t['tag']))
            print(f"| {arm} | {M or '-'} | {','.join(L)} {t['tag']} | {t['finished']} | {t['sec']:.0f} | {t['in_tokens'] / t['sec']:,.0f} | {t['prefill_tok_s']:,.0f} | "
                  f"{t['gpu_peak_extra'] / 2 ** 30:.1f} | {t['gpu']} |")
    json.dump(J, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
