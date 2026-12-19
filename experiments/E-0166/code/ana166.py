"""E-0166 p1 analysis (login node, numpy only). usage: ana166.py <dir with L*.npz> -> results/data/ana166.json + printed tables. Definitions fixed before the 24-layer results were read (only layer-0 smoke seen)."""
import sys, glob, json, numpy as np
D = sys.argv[1]; HEADS = json.load(open('results/data/heads166.json')); SAMP = [tuple(x) for x in HEADS['sampled']]; FB = [tuple(x) for x in HEADS['feedback']]
WID = [2, 3, 4, 6, 8]; CP = [1024, 2048, 4096, 8192, 16384]; BANDS = [(2, 3), (3, 4), (4, 6), (6, 8)]; rs = np.random.default_rng(166)
cell = {}      # (layer, head, width) -> dict of arrays [N, 5]
for f in sorted(glob.glob(f'{D}/L*.npz'), key=lambda s: int(s.split('/L')[-1].split('.')[0])):
    z = np.load(f); j = int(f.split('/L')[-1].split('.')[0]); ph = z['ph']; bp = z['bp']; hs = z['hs']
    ref = z['rdD_ref'][:, ph]
    q = dict(a=z['A'], b=z['tan2'], c=z['rd_eq'] / ref, aD=z['AD'][:, ph], bD=z['tan2D'][:, ph], cD=z['rdD_eD'][:, ph] / ref, aown=z['Aown'], cown=z['rd_eown'] / ref,
             cross=z['cross'], Edec=z['Edec'], step2=z['st_step2'] / z['st_cnt'].clip(1), r2=z['st_r2'], below1=z['st_below1'] / z['st_cnt'].clip(1), cnt=z['st_cnt'], step2sum=z['st_step2'], hist=z['hist'])
    for p_ in range(len(ph)): cell[(j, int(hs[ph[p_]]), int(bp[p_]))] = {k: v[:, p_] for k, v in q.items()}
layers = sorted(set(k[0] for k in cell)); print('layers present', layers, 'cells', len(cell))
def heads_of(group): return [h for h in (SAMP if group == 'S' else FB) if all((h[0], h[1], w) in cell for w in WID)]
S = heads_of('S'); F = heads_of('F'); print('sampled heads complete', len(S), 'feedback', len(F))
def arr(hh, key, w, ci): return np.stack([cell[(l, h, w)][key][:, ci] for l, h in hh])        # [heads, N]
def ln(x): return np.log(np.clip(x, 1e-300, None))
def boot(fn, N=12, B=1000):
    """fn(trace_index_array) -> scalar or vector; returns point, 2.5, 97.5 percentiles over trace resamples"""
    pt = fn(np.arange(N)); bs = np.stack([fn(rs.integers(0, N, N)) for _ in range(B)]); return pt, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
OUT = {}
def drops(hh, key, ci, per='bit', sq=False):
    """returns per band: function of trace idx -> per-head drop [heads] (mean of log over traces, per bit or per ln step)"""
    res = {}
    for lo, hi in BANDS:
        xl, xh = arr(hh, key, lo, ci), arr(hh, key, hi, ci)
        if per == 'bit': den = np.full(len(hh), hi - lo, float)
        def f(idx, xl=xl, xh=xh, lo=lo, hi=hi):
            d = (ln(xl[:, idx]).mean(1) - ln(xh[:, idx]).mean(1))
            if per == 'bit': return d / (hi - lo)
            sl = np.stack([ln(cell[(l, h, lo)]['step2'][idx][:, ci]).mean() for l, h in hh]); sh = np.stack([ln(cell[(l, h, hi)]['step2'][idx][:, ci]).mean() for l, h in hh])
            return d / (0.5 * (sl - sh))          # per ln of the rms step
        res[(lo, hi)] = f
    return res
def table(hh, key, ci, per='bit'):
    r = {}
    for bnd, f in drops(hh, key, ci, per).items():
        med = lambda idx, f=f: np.array([np.median(f(idx)), np.percentile(f(idx), 25), np.percentile(f(idx), 75)])
        pt, lo, hi = boot(med); r[bnd] = dict(median=float(pt[0]), ci=[float(lo[0]), float(hi[0])], q25=float(pt[1]), q75=float(pt[2]))
    return r
def show(name, t): print(f'{name:34s}', '  '.join(f'{b[0]}->{b[1]} {v["median"]:6.2f} [{v["ci"][0]:5.2f},{v["ci"][1]:5.2f}] iqr {v["q25"]:5.2f}..{v["q75"]:5.2f}' for b, v in t.items()))
if len(S) >= 4:
  print('\n== step 3: drop of ln per added bit (median over sampled heads; 95% trace-bootstrap interval; spread = quartiles across heads); first power 0.69, squared 1.39')
  for ci in (2,):
    for key, nm in [('a', '(a) state err2/ref2 full'), ('b', '(b) tan2 full'), ('c', '(c) read err full'), ('aD', '(d) state, queue alone'), ('bD', '(d) tan2, queue alone'), ('cD', '(d) read, queue alone'), ('aown', 'own rounding state (full - queue-only)'), ('cown', 'own rounding read')]:
        t = table(S, key, ci); OUT[f'drop_bit_{key}_cp{CP[ci]}'] = {f'{b[0]}-{b[1]}': v for b, v in t.items()}; show(f'cp {CP[ci]} {nm}', t)
  print('\n-- same, other checkpoints (full a, b, c and own)')
  for ci in (0, 1, 3, 4):
    for key in ('a', 'b', 'c', 'aown', 'cown'):
        t = table(S, key, ci); OUT[f'drop_bit_{key}_cp{CP[ci]}'] = {f'{b[0]}-{b[1]}': v for b, v in t.items()}; show(f'cp {CP[ci]} {key}', t)
  print('\n-- stratified (rule added after seeing that heads are bimodal): per band keep heads whose full state error at the lower width is < 0.3 (unsaturated) and whose own-rounding error at the higher width exceeds 3x the queue-alone error (own-dominated); cp 4096, trace-mean values')
  for lo, hi in BANDS:
      al = np.stack([cell[(l, h, lo)]['a'][:, 2].mean() for l, h in S]); ao = np.stack([cell[(l, h, hi)]['aown'][:, 2].mean() for l, h in S]); aq = np.stack([cell[(l, h, hi)]['aD'][:, 2].mean() for l, h in S])
      mk = (al < 0.3) & (ao > 3 * aq); hh = [x for x, m_ in zip(S, mk) if m_]
      if len(hh) < 5: print(f'  {lo}->{hi}: only {len(hh)} heads'); continue
      row = []
      for key in ('a', 'b', 'c', 'aown', 'cown'):
          xl, xh = arr(hh, key, lo, 2), arr(hh, key, hi, 2)
          f = lambda idx, xl=xl, xh=xh: np.median((ln(xl[:, idx]).mean(1) - ln(xh[:, idx]).mean(1)) / (hi - lo)); pt, l_, h_ = boot(f)
          row.append(f'{key} {pt:5.2f} [{l_:5.2f},{h_:5.2f}]'); OUT[f'strat_{key}_{lo}-{hi}'] = dict(n=len(hh), median=float(pt), ci=[float(l_), float(h_)])
      print(f'  {lo}->{hi}: n={len(hh)}  ' + '  '.join(row))
  print('\n-- drop per ln(rms step) (a first-power law in the step gives 1, a square law 2)')
  for key in ('a', 'b', 'c', 'aown', 'cown'):
      t = table(S, key, 2, 'step'); OUT[f'drop_step_{key}_cp4096'] = {f'{b[0]}-{b[1]}': v for b, v in t.items()}; show(f'cp 4096 {key}', t)
  st = {}
  for lo, hi in BANDS:
      r = np.stack([0.5 * (ln(cell[(l, h, lo)]['step2'][:, 2]).mean() - ln(cell[(l, h, hi)]['step2'][:, 2]).mean()) for l, h in S]) / (hi - lo); st[f'{lo}-{hi}'] = [float(np.median(r)), float(np.percentile(r, 25)), float(np.percentile(r, 75))]
  OUT['ln_step_ratio_per_bit'] = st; print('actual ln(rms step) fall per bit (median, q25, q75):', st, ' (ln 2 = 0.693)')
  print('\n== step 4: one re-rounding (sampled heads; pooled over traces and checkpoints windows)')
  tab4 = {}
  for w in WID:
      r2 = np.stack([cell[(l, h, w)]['r2'].sum() for l, h in S]); s2 = np.stack([cell[(l, h, w)]['step2sum'].sum() for l, h in S]); rho = r2 / (s2 / 12)
      b1 = np.stack([(cell[(l, h, w)]['below1'] * cell[(l, h, w)]['cnt']).sum() / cell[(l, h, w)]['cnt'].sum() for l, h in S])
      hist = np.stack([cell[(l, h, w)]['hist'].sum((0, 1)) for l, h in S]); c = np.cumsum(hist, 1) / hist.sum(1, keepdims=True)
      med_ratio = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 65)[1:][np.argmax(c >= 0.5, 1)]) ; ps = lambda x: [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))]
      tab4[w] = dict(rho=ps(rho), below1=ps(b1), median_move_over_step=ps(med_ratio)); print(f'width {w}: r2/(step2/12) median {ps(rho)[0]:.3f} [q25 {ps(rho)[1]:.3f}, q75 {ps(rho)[2]:.3f}]; share of per-token movement < step {ps(b1)[0]:.3f} [{ps(b1)[1]:.3f}, {ps(b1)[2]:.3f}]; median |movement|/step {ps(med_ratio)[0]:.2f} [{ps(med_ratio)[1]:.2f}, {ps(med_ratio)[2]:.2f}]')
  OUT['step4_rho'] = tab4
  print('  injected energy by decay alone (Edec) vs true accumulated own error (Aown), ratio true/decay-alone, median over heads [bootstrap over traces]; cross = <e_own,e_queue>/ref2 relative to own')
  for ci in range(5):
      row = []
      for w in WID:
          f = lambda idx, w=w, ci=ci: np.median([np.mean(cell[(l, h, w)]['aown'][idx, ci]) / np.mean(cell[(l, h, w)]['Edec'][idx, ci]) for l, h in S])
          pt, lo, hi = boot(f); row.append(f'w{w} {pt:5.2f} [{lo:4.2f},{hi:4.2f}]'); OUT[f'ratio_true_over_decay_cp{CP[ci]}_w{w}'] = [float(pt), float(lo), float(hi)]
      print(f'  cp {CP[ci]:6d}:', '  '.join(row))
  print('  share of the full state error that is own rounding (aown/a), and queue alone (aD/a), median over heads, cp 4096:')
  for w in WID:
      ow = np.median([np.mean(cell[(l, h, w)]['aown'][:, 2]) / np.mean(cell[(l, h, w)]['a'][:, 2]) for l, h in S]); qd = np.median([np.mean(cell[(l, h, w)]['aD'][:, 2]) / np.mean(cell[(l, h, w)]['a'][:, 2]) for l, h in S])
      cr = np.median([np.mean(cell[(l, h, w)]['cross'][:, 2]) / np.mean(cell[(l, h, w)]['aown'][:, 2]) for l, h in S]); print(f'   w{w}: own/full {ow:.4f}  queue-alone/full {qd:.3f}  cross/own {cr:.2f}'); OUT[f'share_w{w}'] = dict(own_over_full=float(ow), queue_over_full=float(qd), cross_over_own=float(cr))
  # ---- step 5
  print('\n== step 5: against the full-network numbers (E-0157 stat_*.npz, same heads and widths, token 4096; tan2 trace median per plan, mean over plans that gave the head that width)')
  import os
  net = {}; base = '../E-0157/results/data'
  for f in sorted(glob.glob(f'{base}/stat_*.npz')):
      n = os.path.basename(f)[5:-4]
      if n.startswith('F32'): continue
      bpath = f'{base}/bits_{n}.npy'
      if not os.path.exists(bpath): bpath = f'../E-0157/results/plans/{n}.npy'
      z = np.load(f); k = z['key']; v = z['val']; bits = np.load(bpath).reshape(24, 32); s2 = np.clip(v[:, :, 3] ** 2, 1e-9, 1 - 1e-12); L = np.log(s2 / (1 - s2)); m = k[:, 1] == 4096
      for (l, h) in S + F:
          w = int(bits[l, h])
          if w in WID: net.setdefault((l, h, w), []).append(np.median(L[m & (k[:, 2] == l)][:, h]))
  netm = {k_: float(np.mean(v)) for k_, v in net.items()}; print('network cells available for sampled/feedback heads:', len(netm))
  for lo, hi in BANDS:
      hh = [x for x in S if (x[0], x[1], lo) in netm and (x[0], x[1], hi) in netm]
      if len(hh) < 3: print(f'  {lo}->{hi}: network drop needs the same head at both widths: n={len(hh)}'); continue
      nd = np.array([(netm[(l, h, lo)] - netm[(l, h, hi)]) / (hi - lo) for l, h in hh]); ld = np.array([(ln(cell[(l, h, lo)]['b'][:, 2]).mean() - ln(cell[(l, h, hi)]['b'][:, 2]).mean()) / (hi - lo) for l, h in hh])
      od = np.array([(ln(cell[(l, h, lo)]['aown'][:, 2]).mean() - ln(cell[(l, h, hi)]['aown'][:, 2]).mean()) / (hi - lo) for l, h in hh])
      OUT[f'net_drop_{lo}-{hi}'] = dict(n=len(hh), network=float(np.median(nd)), local_b=float(np.median(ld)), local_own=float(np.median(od)))
      print(f'  {lo}->{hi}: n={len(hh)} heads with both widths in the network plans: network drop {np.median(nd):.2f}  local tan2 drop {np.median(ld):.2f}  local own-rounding drop {np.median(od):.2f}')
  fed = {}
  for w in WID:
      hh = [x for x in S if (x[0], x[1], w) in netm]
      if not hh: continue
      rat = np.array([np.mean(cell[(l, h, w)]['b'][:, 2]) / np.exp(netm[(l, h, w)]) for l, h in hh]); fed[w] = (len(hh), float(np.median(rat)), float(np.percentile(rat, 25)), float(np.percentile(rat, 75)))
      print(f'  width {w}: n={len(hh)} local tan2 / network tan2 median {np.median(rat):.4f} (q25 {np.percentile(rat, 25):.4f}, q75 {np.percentile(rat, 75):.4f}) -> the network error is mostly fed in if this is small')
  OUT['local_over_network_tan2'] = fed
  # ---- step 6
  print('\n== step 6: forecast of the other widths from the 4-bit anchor, RMSE of ln (over heads x widths 2,3,6,8); token 4096')
  cal = np.load('../E-0128/results/p52/calib152.npz'); cw = cal['widths'].tolist(); print('calib widths', cw)
  def eq8(l, h, w): return np.log(cal['cost'][l * 32 + h, cw.index(w)])
  fit_idx = HEADS['fit_idx']; score_idx = HEADS['score_idx']; present = {i for i, x in enumerate(SAMP) if x in S}
  fit_i = [i for i in fit_idx if i in present]; sc_i = [i for i in score_idx if i in present]
  res6 = {}
  for key, nm in [('a', '(a) state err2'), ('b', '(b) tan2'), ('c', '(c) read err'), ('aown', 'own rounding state'), ('cown', 'own rounding read')]:
      X = {(i, w): ln(np.mean(cell[(SAMP[i][0], SAMP[i][1], w)][key][:, 2])) for i in present for w in WID}
      tw = [2, 3, 6, 8]; s_fit = np.mean([(X[(i, 4)] - X[(i, w)]) / (w - 4) for i in fit_i for w in tw])        # common slope per bit, fitted on the fit half
      # (v) 4-bit-only per-head: share of movement >= step at width 4 sets the exponent 1 + share
      def fcast(i, w, m):
          l, h = SAMP[i]; x4 = X[(i, 4)]
          if m == 'i': return x4 - np.log(2) * (w - 4)
          if m == 'ii': return x4 - 2 * np.log(2) * (w - 4)
          if m == 'iii': return x4 + eq8(l, h, w) - eq8(l, h, 4)
          if m == 'iv': return x4 - s_fit * (w - 4)
          if m == 'v': sh = 1 - np.mean(cell[(l, h, 4)]['below1']); return x4 - np.log(2) * (1 + sh) * (w - 4)
          if m == 'vi': return x4                      # width ignored
      line = {}
      for m in ('i', 'ii', 'iii', 'iv', 'v', 'vi'):
          for nmset, idxs in (('score48', sc_i), ('all', sorted(present))):
              if m == 'iv' and nmset == 'all': continue
              e = np.array([[fcast(i, w, m) - X[(i, w)] for w in tw] for i in idxs]); f = lambda ix, e=e: np.sqrt((e[ix] ** 2).mean())
              pt, lo, hi = (np.sqrt((e ** 2).mean()), *np.percentile([f(rs.integers(0, len(e), len(e))) for _ in range(1000)], [2.5, 97.5])); line[f'{m}_{nmset}'] = (float(pt), float(lo), float(hi))
      print(f'  {nm}: fitted common slope {s_fit:.3f}/bit (first power {np.log(2):.3f}, square {2 * np.log(2):.3f})'); res6[key] = dict(slope=float(s_fit), **line)
      for k_, v_ in line.items(): print(f'      {k_:12s} RMSE {v_[0]:.3f} [{v_[1]:.3f}, {v_[2]:.3f}]')
  OUT['forecast'] = res6
if F:
  print('\n== feedback heads reported apart (19/14, 19/15, 22/12, 22/16, 22/17): ln tan2 drop per bit, cp 4096, per head (mean over traces)')
  for l, h in F:
      row = []
      for lo, hi in BANDS:
          row.append(f'{lo}->{hi} full {(ln(cell[(l, h, lo)]["b"][:, 2]).mean() - ln(cell[(l, h, hi)]["b"][:, 2]).mean()) / (hi - lo):5.2f} own {(ln(cell[(l, h, lo)]["aown"][:, 2]).mean() - ln(cell[(l, h, hi)]["aown"][:, 2]).mean()) / (hi - lo):5.2f}')
      print(f'  {l}/{h}:', '  '.join(row)); OUT[f'fb_{l}_{h}'] = row
json.dump(OUT, open('results/data/ana166.json', 'w'), indent=1)
