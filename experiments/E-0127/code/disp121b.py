"""E-0121 p1 dispatcher + finisher (kit.sh bg helper; login node, light: squeue / sbatch / small json). One line per poll.
Work (all on Slurm H200 SXM = partitions H200-ZT (-q zt) and H200 (-q add_hpgpu); <= 4 aqrl_ jobs of ours per partition):
  ka      : ka121.sh (known answers on 20 smoke items)
  anchors : anchors121.sh (kvcal121 -> Kmix maps, trace anchors -> fit121 -> joint plans)
  gA<i>   : grid chains of cells that need no calibration (PK anchor, E-0118 best cells, PK432 x 4 states, K3 x 4 states) x caps 96 / 128 / 160
  refit   : refit121.sh (after the anchors job ended: fit121b intercept fit -> joint plans again; marker anchors/REFIT_DONE)
  gB<i>   : Kmix x 4 states and JNT x caps (after REFIT_DONE and the kv_mix maps)
disp121b = disp121 + the refit step (same state file); it replaced the disp121 helper at 11:1x on 12-14.
A cell is done when grid/m<M>/pu_<tag>.jsonl has 360 rows. A failed chain is resubmitted once with its missing cells. Submission stops at
the GPU-h guard (sum of end - start of our end lines >= GUARD). When every cell is done: ana121 + tab121 -> results/, copies, DONE.
usage: python3 disp121.py [--dry]"""
import json, os, subprocess, sys, time
P = '/login2-data/leesangjun/SJ/actquant/rloop'; X = f'{P}/experiments/E-0121'; A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121'
JOBS = f'{X}/jobs.jsonl'; STATE = f'{X}/results/disp121_state.json'; GUARD = 28.0; DRY = '--dry' in sys.argv
POOLS = {'zt': ('H200-ZT', '-p H200-ZT -q zt'), 'h200': ('H200', '-p H200 -q add_hpgpu')}
CAPS = (96, 128, 160); E118BEST = {96: 'PK:S20', 128: 'PK:S20', 160: 'PK:S30'}
cellsA = []
for M in CAPS:
    cellsA += [f'PK:fp32:{M}', f'{E118BEST[M]}:{M}'] + [f'{k}:{s}:{M}' for k in ('PK432', 'K3') for s in ('fp32', 'SPK', 'S20', 'S30')]
cellsB = [f'Kmix:{s}:{M}' for M in CAPS for s in ('fp32', 'SPK', 'S20', 'S30')] + [f'JNT:JNT:{M}' for M in CAPS]
def tag(c):
    kv, st, M = c.split(':'); return 'JNT-JNT' if kv == 'JNT' else f'{kv}-{st}'
def slow(c): return 2 if ('S20' in c or 'S30' in c or 'JNT' in c) else 1
def chains(cells, n_per=2):
    """pair a slow cell with a fast one where possible (~1.5-2 h per chain on H200)."""
    s = sorted(cells, key=slow, reverse=True); out = []
    while s:
        a = s.pop(0); b = s.pop(-1) if s else None; out.append([a] + ([b] if b else []))
    return out
def done_cell(c):
    f = f'{A}/grid/m{c.split(":")[2]}/pu_{tag(c)}.jsonl'
    return os.path.exists(f) and sum(1 for _ in open(f)) == 360
def sh(cmd): return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
def ends():
    E = {}
    for l in open(JOBS):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('event') == 'end': E[r['run_id']] = r
    return E
def gpuh(E): return sum((r['end'] - r['start']) / 3600 for r in E.values() if 'start' in r)
def ours(part): return int(sh(f"squeue -u $USER -h -p {part} -o %j | grep -c '^aqrl_'").strip() or 0)
def queued(): return set(sh("squeue -u $USER -h -o %j").split())
def submit(rid, pool, hours, cmd):
    if DRY: print('DRY submit', rid, pool, cmd); return 'dry'
    out = sh(f"cd {X} && ENVF=env121v.sh bash code/x121.sh sub {rid} {pool} {hours:02d}:00:00 '{cmd}'")
    return out.strip().split()[-1] if out.strip() else None
st = json.load(open(STATE)) if os.path.exists(STATE) else dict(sub={}, retried=[], gA=chains(cellsA), gB=None, final=False)
if st.get('gB') is None and os.path.exists(f'{A}/anchors/REFIT_DONE') and os.path.exists(f'{A}/anchors/joint121_plans/joint121.json') and all(os.path.exists(f'{A}/plans/kv_mix{m}.json') for m in (25, 30, 35)):
    st['gB'] = chains(cellsB)
work = [('ka', 'bash code/ka121.sh', 2, []), ('anchors', 'bash code/anchors121.sh', 4, []), ('refit', 'bash code/refit121.sh', 1, [])]
work += [(f'gA{i}', 'bash code/grid121.sh ' + ' '.join(ch), 4, ch) for i, ch in enumerate(st['gA'])]
if st['gB']: work += [(f'gB{i}', 'bash code/grid121.sh ' + ' '.join(ch), 4, ch) for i, ch in enumerate(st['gB'])]
E = ends(); Q = queued(); used = gpuh(E); KA = 'PASS' if os.path.exists(f'{A}/ka/PASS') else ('FAIL' if os.path.exists(f'{A}/ka/FAIL') else 'wait')
for rid, cmd, hrs, cells in work:
    name = f'aqrl_E0121_{rid}'
    if name in Q: continue
    if cells and KA != 'PASS': continue
    if rid == 'refit' and 'anchors' not in E: continue                              # refit only after the anchors job ended                                             # grid only after the known answers pass
    if rid in st['sub']:
        if rid not in E: continue                                                   # submitted, not yet visible as running / ended: wait
        if not cells: continue                                                      # ka / anchors: one shot (read by the PI)
        miss = [c for c in cells if not done_cell(c)]
        if not miss or rid in st['retried']: continue
        rid2 = rid + 'r'; st['retried'].append(rid)
        if used >= GUARD: continue
        pool = min(POOLS, key=lambda p: ours(POOLS[p][0]))
        if ours(POOLS[pool][0]) >= 4: continue
        st['sub'][rid2] = submit(rid2, pool, hrs, 'bash code/grid121.sh ' + ' '.join(miss)); continue
    if cells and all(done_cell(c) for c in cells): continue
    if used >= GUARD: continue
    pool = min(POOLS, key=lambda p: ours(POOLS[p][0]))
    if ours(POOLS[pool][0]) >= 4: continue
    st['sub'][rid] = submit(rid, pool, hrs, cmd)
allc = cellsA + cellsB; nd = sum(done_cell(c) for c in allc)
msg = f"[disp121b] {time.strftime('%m-%d %H:%M:%S')} KA {KA} cells done {nd}/{len(allc)} gB {'ready' if st['gB'] else 'waiting refit'} submitted {len(st['sub'])} ended {len([r for r in st['sub'] if r in E])} GPU-h {used:.2f} queued {sorted(q for q in Q if 'E0121' in q)}"
if nd == len(allc) and not st['final']:
    r = sh(f"cd {X} && bash code/final121.sh 2>&1 | tail -5"); st['final'] = True; msg += ' | FINAL ' + r.replace('\n', ' / ')
json.dump(st, open(STATE, 'w'), indent=1)
print(msg, flush=True)
