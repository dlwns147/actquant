"""E-0120 analysis (rules fixed before the dev rows were read; written during the smoke).
Per item (bf16 = primary 8 items; fp32 = 4 items, reported apart):
  K_win  = mean KL(w0 PK-read || w1 BF-read) over the last 512 window steps            (in-window divergence, logits)
  D_win  = mean over the 24 GDN layers of the relative Frobenius state difference (w0, w1) at the window end (8,192)   (in-window, state)
  K_c[a,b) = mean KL(c0 S_P || c1 S_B) over carry steps [a, b) (common PK KV, forced tokens); K_f[a,b) = the same for the cross-pass floor
             (S_P alone, batch 1, vs c0); excess E = K_c - K_f
  D_c(tau) / D_f(tau) = layer-mean state difference c0-c1 / c0-floor at carry step tau
  decayed (within 512)  : K_c[448,512) <= 2 K_f[448,512)  AND  D_c(512) <= 2 D_f(512)      (excess at most the floor itself)
  persists (after 2K)   : E[1536,2048) >= 0.5 K_win      AND  (D_c(2048) - D_f(2048)) >= 0.5 D_win
Frozen outcome (prereg): decayed on >= 6/8 -> persistence ~0, K2 retired, allocator memoryless; persists on >= 4/8 -> generation test queued iff
(X) <= 843.75 GPU-s per eligible item and >= 256 eligible items, else held infeasible; otherwise descriptive, K2 retired unless (X) is cheap
(= the same two (X) conditions).
(X) = screen GPU-s (job wall incl. engine start, both shards) / eligible screened items + mean per dev item of (prefill + window + 4-arm generation)
GPU-s (the carry / floor passes of this check are not part of the generation test). Eligible items in the pool = rate x pool (Wilson 95% bounds).
usage: python ana120.py <dev dir> <sel120.json> <screen jobs.jsonl> <pool120_info.json> <out json>"""
import glob, json, math, sys
dd, self_, jf, pinf, out = sys.argv[1:6]
sel = json.load(open(self_)); info = sel['info']; pool = json.load(open(pinf))['pool']
m = lambda L, lo, hi: sum(L[lo:hi]) / max(len(L[lo:hi]), 1)
lm = lambda v: sum(v) / len(v)
def at(R, tau):
    j = R['sd_at'].index(tau); return j
def wilson(k, n, z=1.96):
    if n == 0: return (0, 1)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
rows = {}
for fn in sorted(glob.glob(f'{dd}/*.json')):
    r = json.load(open(fn)); W = len(r['window']['kl']['01']); C = len(r['carry']['kl']['01'])
    RW, RC, FL = r['window'], r['carry'], r['floor']
    K_win = m(RW['kl']['01'], W - 512, W); D_win = lm(RW['sd']['01'][at(RW, W)])
    ent = dict(key=r['key'], level=r['level'], fp32=r['fp32'], P=r['P'], stages=r['stages'], K_win=K_win, D_win=D_win,
               D_win_layers=RW['sd']['01'][at(RW, W)], K_win_full=m(RW['kl']['01'], 0, W), win_top1_01=RW['top1']['01'] / W,
               win_nll_mean=dict(PK=m(RW['nll'][0], 0, W), BF=m(RW['nll'][1], 0, W)))
    curve = []
    for lo, hi in ((0, 64), (64, 128), (128, 256), (256, 384), (448, 512), (512, 1024), (1024, 1536), (1536, 2048)):
        if hi > C: break
        curve.append(dict(lo=lo, hi=hi, K_c=m(RC['kl']['01'], lo, hi), K_f=m(FL['kl'], lo, hi), K_c2=m(RC['kl']['02'], lo, hi), K_c3=m(RC['kl']['03'], lo, hi)))
    ent['kl_curve'] = curve
    sdc = []
    for tau in RC['sd_at']:
        j = at(RC, tau); jf_ = FL['sd_at'].index(tau)
        sdc.append(dict(tau=tau, D_c=lm(RC['sd']['01'][j]), D_f=lm(FL['sd'][jf_]), D_c2=lm(RC['sd']['02'][j]), D_c3=lm(RC['sd']['03'][j])))
    ent['sd_curve'] = sdc
    g = lambda tau: next(x for x in sdc if x['tau'] == tau)
    if C >= 2048:
        K512, F512 = m(RC['kl']['01'], 448, 512), m(FL['kl'], 448, 512); D512, DF512 = g(512)['D_c'], g(512)['D_f']
        E2k = m(RC['kl']['01'], 1536, 2048) - m(FL['kl'], 1536, 2048); DE2k = g(2048)['D_c'] - g(2048)['D_f']
        ent.update(decayed=bool(K512 <= 2 * F512 and D512 <= 2 * DF512), persists=bool(E2k >= 0.5 * K_win and DE2k >= 0.5 * D_win),
                   ratio_kl_2k=E2k / K_win if K_win else None, ratio_sd_2k=DE2k / D_win if D_win else None, ratio_kl_512=(K512 - F512) / K_win if K_win else None,
                   ratio_sd_512=(D512 - DF512) / D_win if D_win else None, sd_layers_2k=RC['sd']['01'][at(RC, 2048)], sd_layers_2k_floor=FL['sd'][FL['sd_at'].index(2048)],
                   carry_top1_01=RC['top1']['01'] / C, floor_top1=FL['top1'] / C, carry_nll_mean=dict(SP=m(RC['nll'][0], 0, C), SB=m(RC['nll'][1], 0, C), SB_untied=m(RC['nll'][3], 0, C)))
    ent.update(checks=r['checks'], timing=r['timing'], peak_gib=r['peak_gib'], gen={k: {k2: v2 for k2, v2 in g.items() if k2 != 'gen_ids'} for k, g in (r.get('gen') or {}).items()})
    rows[(r['key'], r['fp32'])] = ent
B = [v for v in rows.values() if not v['fp32'] and 'decayed' in v]; FP = [v for v in rows.values() if v['fp32'] and 'decayed' in v]
nd, npst = sum(v['decayed'] for v in B), sum(v['persists'] for v in B)
# (X)
J = [json.loads(l) for l in open(jf)]
scr = [x for x in J if x.get('event') == 'end' and x['run_id'].startswith('E-0120-screen-s')]
screen_gpus = sum(x['end'] - x['start'] for x in scr)
el = info['eligible']; per_el_screen = screen_gpus / el if el else None
G = [v for v in B if v.get('gen')]
per_item = lm([v['timing']['prefill_s'] + v['timing']['window_s'] + v['timing']['gen_s'] for v in G]) if G else None
X = per_el_screen + per_item if (per_el_screen is not None and per_item is not None) else None
lo, hi = wilson(el, info['rows'])
X_ok = X is not None and X <= 843.75 and info['eligible_rate'] * pool >= 256
if len(B) < 8: outcome = f'incomplete ({len(B)}/8 bf16 items)'
elif nd >= 6: outcome = 'C: decayed >= 6/8 -> persistence ~0: K2 retired, allocator stays memoryless'
elif npst >= 4: outcome = 'C: persists >= 4/8 -> ' + ('generation test queued (Codex-authored prereg, WIN/KILL on the persisting fraction)' if X_ok else 'held as infeasible ((X) fails)')
else: outcome = 'C: in between -> recorded descriptive; ' + ('(X) cheap -> K2 not retired' if X_ok else 'K2 retired ((X) not cheap)')
res = dict(rule=__doc__.split('usage:')[0], n_bf16=len(B), n_fp32=len(FP), decayed_bf16=nd, persists_bf16=npst,
           decayed_fp32=sum(v['decayed'] for v in FP), persists_fp32=sum(v['persists'] for v in FP),
           X=dict(screen_gpu_s=screen_gpus, screen_jobs=len(scr), screened=info['rows'], eligible=el, rate=info['eligible_rate'], rate_wilson=[lo, hi],
                  pool=pool, eligible_in_pool_est=info['eligible_rate'] * pool, eligible_in_pool_wilson=[lo * pool, hi * pool],
                  screen_gpu_s_per_eligible=per_el_screen, item_gpu_s=per_item, n_gen_items=len(G), X_gpu_s_per_eligible=X, X_ok=X_ok),
           outcome=outcome, items={f"{k[0]}{'|fp32' if k[1] else ''}": v for k, v in rows.items()})
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('items', 'rule')}, indent=1))
for v in sorted(rows.values(), key=lambda v: (v['fp32'], v['key'])):
    print(f"{v['key'][:40]:40s} fp32={v['fp32']!s:5s} K_win {v['K_win']:.4f} D_win {v['D_win']:.4f} | r_kl512 {v.get('ratio_kl_512')} r_sd512 {v.get('ratio_sd_512')} "
          f"| r_kl2k {v.get('ratio_kl_2k')} r_sd2k {v.get('ratio_sd_2k')} | dec {v.get('decayed')} per {v.get('persists')} | gen {v.get('gen')}")
