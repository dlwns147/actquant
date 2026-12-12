"""E-0098 exec_20: throughput vs batch (MF) for every joint arm on engine98u (bench98t workload: 512 MATH items = E-0090 + new200 +
short200, cap 16,384, E-0100 sampling / seeds, --window W --no-rows, one gs15 GPU per run).
  python bench98w.py chains <out_root> [W=600]   one sequential command chain per GPU (launch each with x20.sh run <rid> <gpu> "<cmd>")
  python bench98w.py table <out_root> [x19_bench_dir]
table: per (arm, MF) from <out_root>/m<MF>/log_<arm>.txt (the run98u stdout) + timing_<arm>.jsonl:
  window tok/s = tokens / wall (wall includes the first fill's prefills), full-slice tok/s = mean interval rate while live == MF (after the
  first interval), wall ms per step over the same intervals (decode step + refill prefills + host), peak GiB (torch max allocated).
  x19_bench_dir: the exec_19 20-min runs at the largest MF (their 30-s trace, first 600 s, has no call counts -> step ms = MF / rate)."""
import glob, json, os, re, sys

ITEMS = ','.join(['/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json',
                  '/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json', '/SSD/actquant_rloop/E-0100/short200.json'])
ARMS = ['R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']
MAXMF = dict(R=352, K=416, K2=512, S5=416, K3S5=512, K2S5=512)          # exec_19 (largest multiple of 32 that fits at Tmax 18,432)


def cmd(arm, mf, out, W):
    return (f'mkdir -p {out}/m{mf}; E93_MF={mf} python -u $E98C/run98u.py --row {arm} --name {arm} --out {out}/m{mf} --items {ITEMS} '
            f'--n 512 --cap 16384 --window {W} --no-rows > {out}/m{mf}/log_{arm}.txt 2>&1')


def runs():
    return [(a, m) for a in ARMS for m in (128, 256, 384) if m < MAXMF[a]]


def chains(out, W=600, ngpu=4):
    r = runs(); ch = [[] for _ in range(ngpu)]
    for i, x in enumerate(r): ch[i % ngpu].append(cmd(*x, out, W))
    return ['; '.join(c) for c in ch]


LINE = re.compile(r'\[e98t\] (\d+)s calls (\d+) live (\d+) pool (\d+) tok (\d+) rate (\d+) tok/s .* peak ([\d.]+) GiB')


def one(log, tim, MF):
    pts = [tuple(float(v) for v in m.groups()) for m in map(LINE.search, open(log)) if m]
    d = [json.loads(l) for l in open(tim)][-1] if os.path.exists(tim) else None
    full = [(pts[i - 1], pts[i]) for i in range(2, len(pts)) if pts[i][2] == MF and pts[i - 1][2] == MF]
    rate = sum(b[5] for a, b in full) / len(full) if full else None
    step = sum((b[0] - a[0]) * 1000 / (b[1] - a[1]) for a, b in full) / len(full) if full else None
    return dict(MF=d['MF'] if d else MF, win=round(d['tok_per_s']) if d else None, wall=round(d['wall']) if d else None,
                full=round(rate) if rate else None, step=round(step, 1) if step else None, n_full=len(full),
                first=round(full[0][1][5]) if full else None, last=round(full[-1][1][5]) if full else None,
                peak=round(d['peak_gib'], 1) if d else (pts[-1][6] if pts else None), per_row=round(d['per_row_mib']) if d else None,
                prefill_s=round(d['prefill_s']) if d else None)


def x19(path, arm, W=600):
    f = f'{path}/timing_{arm}.jsonl'
    if not os.path.exists(f): return None
    d = [json.loads(l) for l in open(f)][-1]; tr = [x for x in d['trace'] if x[0] <= W + 1]
    full = [x for x in tr[1:] if x[1] == d['MF']]
    rate = sum(x[2] for x in full) / len(full) if full else None
    win = sum(x[2] * 30 for x in tr[1:]) / tr[-1][0]                      # tokens counted in the 30-s intervals up to ~W / elapsed
    return dict(MF=d['MF'], win=round(win), wall=round(tr[-1][0]), full=round(rate) if rate else None,
                step=round(d['MF'] * 1000 / rate, 1) if rate else None, n_full=len(full), first=full[0][2] if full else None,
                last=full[-1][2] if full else None, peak=round(d['peak_gib'], 1), per_row=round(d['per_row_mib']), prefill_s=round(d['prefill_s']), src='x19 20-min run, first 600 s')


def table(out, x19dir=None):
    print('| arm | MF | per-row MiB | peak GiB | window tok/s (10 min) | full-slice tok/s (mean) | first / last full interval | wall ms / step | intervals | first-fill prefill s | source |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for a in ARMS:
        rows = []
        for m in (128, 256, 384, 512):
            lg = f'{out}/m{m}/log_{a}.txt'
            if os.path.exists(lg): rows.append(dict(one(lg, f'{out}/m{m}/timing_{a}.jsonl', m), src='x20'))
        if x19dir:
            r = x19(x19dir, a)
            if r: rows.append(r)
        for r in rows:
            print(f"| {a} | {r['MF']} | {r['per_row']} | {r['peak']} | {r['win']} | {r['full']} | {r['first']} / {r['last']} | {r['step']} | {r['n_full']} | {r['prefill_s']} | {r['src']} |")


if __name__ == '__main__':
    if sys.argv[1] == 'chains':
        for c in chains(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 600): print(c)
    else: table(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
