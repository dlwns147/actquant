"""E-0126 p8: GPU idle gaps in a torch-profiler chrome trace (kernel / memcpy / memset events on all streams merged).
usage: gaps126.py trace.json [min_gap_us=100]: busy %, total gap time, gap time by (previous kernel -> next kernel) top 15, gap-length histogram."""
import json, sys, collections
tr = json.load(open(sys.argv[1])); mg = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
ev = [e for e in tr['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
ev.sort(key=lambda e: e['ts']); t0 = ev[0]['ts']; t1 = max(e['ts'] + e['dur'] for e in ev)
busy = 0; end = t0; gaps = []; prev = None
for e in ev:
    s, d = e['ts'], e['dur']
    if s > end:
        g = s - end
        if g >= mg: gaps.append((g, prev['name'][:60], e['name'][:60]))
        busy += d; end = s + d
    elif s + d > end: busy += s + d - end; end = s + d
    prev = e if (prev is None or s + d >= prev['ts'] + prev['dur']) else prev
span = t1 - t0
print(f'span {span / 1e3:.1f} ms, busy {100 * busy / span:.1f} %, gaps >= {mg} us: n={len(gaps)} total {sum(g[0] for g in gaps) / 1e3:.1f} ms')
agg = collections.defaultdict(lambda: [0, 0.0])
for g, a, b in gaps: agg[(a, b)][0] += 1; agg[(a, b)][1] += g
for (a, b), (n, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:15]: print(f'{t / 1e3:8.1f} ms n={n:4d}  {a} -> {b}')
h = collections.Counter(); [h.update([int(min(g[0], 100000) // 1 and 10 ** len(str(int(g[0]))))]) for g in gaps]
print('gap length decades (us upper):', dict(sorted(h.items())))
