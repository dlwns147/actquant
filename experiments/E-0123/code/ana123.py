"""E-0123 p2: read meas/m<M>/timing_<arm>-<N>.jsonl (twin / rebuild) and print the gate quantities: tok/s, transition gap, peak bytes / ledger.
usage: python3 ana123.py <dir> <N>"""
import json, sys, statistics as st
d, N = sys.argv[1], sys.argv[2]
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else None
for arm in ('twin', 'rebuild'):
    try: r = [json.loads(l) for l in open(f'{d}/timing_{arm}-{N}.jsonl')][-1]
    except Exception as e: print(arm, 'missing', e); continue
    ev = r['events']; g = [e['gap'] for e in ev if 'gap' in e and not e.get('dry_peak')]; pg = [e['pre_gap'] for e in ev if 'pre_gap' in e]
    rb = [e for e in ev if e.get('rebuilt')]
    print(f"ARM {arm} M {r['M']} n {r['n']} finished {r['finished']} sec {r['sec']:.0f} gen_tokens {r['gen_tokens']} tok/s {r['gen_tokens'] / r['sec']:.0f} triggers {len(ev)} rebuilt {len(rb)} "
          f"errors {sum(1 for e in ev if e.get('error'))} fallback {sum(1 for e in ev if e.get('fallback'))}")
    if g: print(f"  gap at transition (s): median {st.median(g):.3f} p90 {q(g, .9):.3f} max {max(g):.3f}   (normal step gap before: median {st.median(pg):.3f})" if pg else f"  gap median {st.median(g):.3f} max {max(g):.3f}")
    if rb:
        lp = [e['ledger_peak'] for e in rb]; pk = [e['peak_bytes'] for e in rb]; ks = [e['plan']['k'] for e in rb]
        print(f"  replay_sec median {st.median([e['replay_sec'] for e in rb]):.2f} max {max(e['replay_sec'] for e in rb):.2f}; transient bytes median {st.median(pk) / 1e6:.2f} MB max {max(pk) / 1e6:.2f} MB; "
              f"ledger peak max {max(lp) / 1e6:.2f} MB vs M {rb[0]['M'] / 1e6:.0f} MB, over cap: {sum(1 for e in rb if not e['ledger_ok'])}; demoted groups k median {st.median(ks)}")
