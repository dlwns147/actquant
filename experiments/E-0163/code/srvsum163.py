"""summaries of the stage B serving smoke runs (no accuracy is read or written). usage: srvsum163.py smoke/<run> ...
per run: generated tokens, wall, tok/s over the whole run, tok/s after warm-up (> 120 s, to the end of the run), tok/s while the pool still refills (pool > 0, > 120 s),
device peak (nvidia-smi memory.used, 1 s polls), process peak (compute-apps used_memory), torch peak allocated (log)."""
import re, sys, os, json
for d in sys.argv[1:]:
    log = open(f'{d}/run.log', errors='ignore').read()
    rows = [(float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))) for m in re.finditer(r'\[e98t\] (\d+)s calls (\d+) live (\d+) pool (\d+) tok (\d+) rate (\d+) tok/s', log)]
    fin = re.search(r'finished (\d+)s (\d+) tok (\d+) tok/s MF (\d+) B (\d+) peak ([\d.]+) GiB', log)
    mem = [l.split('|') for l in open(f'{d}/mem.log') if '|' in l]
    dev = max((int(a.split()[1]) for a, b in mem if len(a.split()) > 1), default=0); proc = max((int(x) for a, b in mem for x in b.split()), default=0)
    out = dict(run=os.path.basename(d), device_peak_mib=dev, process_peak_mib=proc)
    if fin:
        wall, tok, tps, mf, B, peak = int(fin.group(1)), int(fin.group(2)), int(fin.group(3)), int(fin.group(4)), int(fin.group(5)), float(fin.group(6))
        out.update(wall_s=wall, tokens=tok, tok_per_s_whole=tps, MF=mf, B=B, torch_peak_gib=peak)
        w = [r for r in rows if r[0] >= 120]
        if w:
            t0, k0 = w[0][0], w[0][4]; out['tok_per_s_after_warmup'] = round((tok - k0) / (wall - t0))
            ref = [r for r in w if r[3] > 0]
            if len(ref) >= 2: out['tok_per_s_refill_phase'] = round((ref[-1][4] - ref[0][4]) / (ref[-1][0] - ref[0][0]))
    else: out['status'] = 'not finished' + (f' (last log {rows[-1][0]:.0f}s, tok {rows[-1][4]})' if rows else '')
    print(json.dumps(out))
