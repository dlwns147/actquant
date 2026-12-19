import json, glob, os
rows = {}
for f in sorted(glob.glob('data/thr_out/timing_thr_*.jsonl')):
    t = [json.loads(l) for l in open(f)][-1]; tag = os.path.basename(f)[len('timing_thr_'):-6]; m, it, n = tag.split('_')[0], tag.split('_')[1], tag.split('_')[2]
    rows[(it, n, m)] = (t['n'], t['sec'], t['gen_tokens'], t['gen_tokens'] / t['sec'])
for it, n in (('math120', 'n0'), ('zebra120', 'n0'), ('math120', 'n1'), ('zebra120', 'n1')):
    print(f'| {it} {"all 120 items" if n == "n0" else "1 item"} | ' + ' | '.join((lambda r: f'{r[3]:.0f} ({r[2]} tok, {r[1]:.0f} s)' if r else '-')(rows.get((it, n, m))) for m in ('fp32', 'STEPo', 'STEPr', 'PACEo', 'PACEr')) + ' |')
