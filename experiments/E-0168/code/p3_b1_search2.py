"""E-0168 p3 B1: bounded whole-plan replay search from DB7 (runs in aqrl_main, GPUs given on the command line).
Round r (1..3): propose the 24 cheapest (increasing Eq. 8 delta, ties by donor head then recipient head) head-disjoint equal-byte paired width exchanges of the incumbent,
WRITE the proposal list (proposals_r.json, sha256) BEFORE any replay, replay every resulting complete plan (mean teacher-to-plan JSD, 8 WikiText prefixes, every 5th position... as the harness scores),
move only to the plan with the lowest JSD if it beats the incumbent; otherwise stop. usage: b1_search.py <gpus csv> <rounds> [--nprop 24]"""
import sys, os, json, glob, hashlib, subprocess, time, copy, numpy as np, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0168/p3/code'); import p1_mod as p1
B = '/SSD/actquant_rloop/E-0168/p3/b1'; os.makedirs(B + '/plans', exist_ok=True); GP = [int(x) for x in sys.argv[1].split(',')]; RN = int(sys.argv[2]); NP = 24
menu = p1.menu; hb = p1.hbytes; menu_i = {w: i for i, w in enumerate(menu)}
Z = np.load('/SSD/actquant_rloop/E-0168/p3/calib152.npz'); c7 = Z['cost'].astype(float)[:, :5]
base = torch.load('/SSD/actquant_rloop/E-0159/plans/plan_DB7.pt', map_location='cpu', weights_only=False); keys = sorted(base['plan'], key=lambda k: int(k))
db7 = np.load('/SSD/actquant_rloop/E-0168/p3/bits_DB7.npy').astype(int)
for l, k in enumerate(keys): assert (base['plan'][k][0].numpy() == db7[l * 32:(l + 1) * 32]).all()
sha = lambda b: hashlib.sha256(np.asarray(b, dtype=np.int8).tobytes()).hexdigest()
def mkplan(bits, f):
    d = copy.deepcopy(base)
    for l, k in enumerate(keys): d['plan'][k] = (torch.tensor(bits[l * 32:(l + 1) * 32], dtype=base['plan'][k][0].dtype), base['plan'][k][1])
    torch.save(d, f)
def propose(cur, k=NP):
    donors = []; recs = []
    for h in range(768):
        i = menu_i[int(cur[h])]
        if i > 0: donors.append((h, i, hb[i] - hb[i - 1], c7[h, i - 1] - c7[h, i]))
        if i < 4: recs.append((h, i, hb[i + 1] - hb[i], c7[h, i + 1] - c7[h, i]))
    cand = []
    for s in sorted(set(int(d[2]) for d in donors)):
        D = [d for d in donors if d[2] == s]; Rr = [r for r in recs if r[2] == s]
        for d in D:
            for r in Rr:
                if d[0] != r[0]: cand.append((d[3] + r[3], d[0], r[0], d[1], r[1], s))
    cand.sort(); used = set(); out = []
    for dl, dh, rh, di, ri, s in cand:
        if dh in used or rh in used: continue
        used |= {dh, rh}; out.append(dict(donor=dh, recipient=rh, donor_from=menu[di], donor_to=menu[di - 1], rec_from=menu[ri], rec_to=menu[ri + 1], bytes=int(s), eq8_delta=float(dl)))
        if len(out) == k: break
    return out
def run_cells(rn, tags, files):
    done = {os.path.basename(f)[5:].rsplit('_m1000_s16', 1)[0] for f in glob.glob(f'{B}/out/r{rn}_*/PLAN_*_m1000_s16.npz')}
    items = [f'{t}={f}={p1.by(np.load(f.replace(".pt", ".npy")))}' for t, f in zip(tags, files) if t not in done]; procs = []
    for gi, g in enumerate(GP):
        mine = items[gi::len(GP)]
        if not mine: continue
        nm = f'r{rn}_h{g}'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)); lg = open(f'{B}/logs_{nm}.log', 'w')
        procs.append((nm, subprocess.Popen(['bash', '/SSD/actquant_rloop/E-0168/p3/code/p3_b1cells.sh', 'cells', nm] + mine, stdout=lg, stderr=subprocess.STDOUT, env=env)))
    for nm, p in procs:
        rc = p.wait(); print('worker', nm, 'rc', rc, flush=True)
        if rc != 0: sys.exit('worker failed ' + nm)
def score(rn, tags):
    S = {}
    for f in glob.glob(f'{B}/out/r{rn}_*/PLAN_*_m1000_s16.npz'):
        z = np.load(f); t = os.path.basename(f)[5:].rsplit('_m1000_s16', 1)[0]; sub = int(z['sub']); L = z['lens']
        S[t] = float(np.mean([z['jsd'][i, np.arange(0, L[i])[np.arange(0, L[i]) % sub == 0]].mean() for i in range(len(L))]))
    return S
cur = db7.copy(); log = []; inc = None
for rn in range(1, RN + 1):
    pf = f'{B}/proposals_r{rn}.json'
    if os.path.exists(pf): P = json.load(open(pf))['proposals']; cur = np.array(json.load(open(pf))['incumbent'])
    else:
        P = propose(cur); json.dump(dict(round=rn, incumbent=[int(x) for x in cur], incumbent_sha256=sha(cur), proposals=P, rule='24 cheapest head-disjoint equal-byte exchanges by Eq. 8 delta ascending, ties donor head then recipient head'), open(pf, 'w'), indent=1)
        open(pf + '.sha256', 'w').write(hashlib.sha256(open(pf, 'rb').read()).hexdigest() + '\n')
    tags = []; files = []
    if rn == 1: tags.append('INC'); mkplan(cur, f'{B}/plans/inc_r{rn}.pt'); np.save(f'{B}/plans/inc_r{rn}.npy', cur); files.append(f'{B}/plans/inc_r{rn}.pt')
    for i, e in enumerate(P):
        b = cur.copy(); assert b[e['donor']] == e['donor_from'] and b[e['recipient']] == e['rec_from']; b[e['donor']] = e['donor_to']; b[e['recipient']] = e['rec_to']
        assert p1.by(b) == p1.by(cur); f = f'{B}/plans/r{rn}_x{i:02d}.pt'; mkplan(b, f); np.save(f.replace('.pt', '.npy'), b); tags.append(f'X{rn}_{i:02d}'); files.append(f)
    t0 = time.time(); run_cells(rn, tags, files); S = score(rn, tags); print('round', rn, 'cells', len(S), 'wall s', time.time() - t0, flush=True)
    if inc is None: inc = S['INC']
    best = min((t for t in tags if t != 'INC'), key=lambda t: (S[t], t)); win = S[best] < inc
    log.append(dict(round=rn, incumbent_jsd=inc, scores={t: S[t] for t in tags}, best=best, best_jsd=S[best], moved=bool(win), wall_s=time.time() - t0))
    json.dump(log, open(f'{B}/search_log.json', 'w'), indent=1)
    if not win: print('no winner in round', rn); break
    cur = np.load(files[tags.index(best)].replace('.pt', '.npy')); inc = S[best]; np.save(f'{B}/plans/winner_r{rn}.npy', cur)
np.save(f'{B}/plans/B1.npy', cur); json.dump(dict(B1_sha256=sha(cur), changed_vs_DB7=int((cur != db7).sum()), bytes=p1.by(cur), rounds=log), open(f'{B}/b1_result.json', 'w'), indent=1); print('B1 done; heads changed vs DB7', int((cur != db7).sum()))
