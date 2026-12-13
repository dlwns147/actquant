"""E-0119 pilot summary -> results/pilot119.json + printed table.
Units: (prefix, donor direction A / B) = 2 per prefix. Rates: exact transformed-operand answer == f(donor value).
Gate 1: zero-lag FP32 transplant (T-Af, T-Bf) donor-following, Wilson 95% lower bound over the 2N units > 20% (also reported: the prefix-level
        rate 'both directions follow', Wilson over N).
Gate 2: explicit-operand control (E-*f and E-*g at lag 0 and at LAG) >= 80% under both precision histories.
Gate 3: eligible held-out prefixes >= 1,024 (sel119 info).  Gate 4: charged GPU-s per prefix (prefill + donor construction + replay + probes) <= 200.
Descriptive: LAG FP32 minus GGA+PW paired difference (units), neutral emits f(A) / f(B) (chance check), neutral = f(C), sham-following, self rows.
Bytes: bytes116.Ledger (E-0111 reservation.json model) KV3 at the longest probe length + fp32 state + conv vs GGA+PW store bytes, against 144.83 MB.
usage: python ana119.py <rows dir> <sel119.json> <reservation.json> <out json>"""
import glob, json, math, sys
import bytes116
d, self_, resf, out = sys.argv[1:5]
R = [json.load(open(f)) for f in sorted(glob.glob(f'{d}/*.json'))]
info = json.load(open(self_))['info']
def wilson(k, n, z=1.959964):
    if n == 0: return (float('nan'),) * 2
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)
lags = sorted({k for r in R for k in r['res']}, key=lambda s: int(s[3:]))
J = dict(n_prefixes=len(R), lags={}, eligible=info)
for lg in lags:
    def rate(rowA, rowB, tgtA='A', tgtB='B'):
        hits = []
        for r in R:
            hits += [r['res'][lg][rowA]['ans'] == r['f'][tgtA], r['res'][lg][rowB]['ans'] == r['f'][tgtB]]
        k = sum(hits); n = len(hits); lo, hi = wilson(k, n)
        return dict(k=k, n=n, rate=k / n if n else float('nan'), wilson_lo=lo, wilson_hi=hi), hits
    L = {}
    for nm, (ra, rb) in dict(T_fp32=('T-Af', 'T-Bf'), T_gga=('T-Ag', 'T-Bg'), E_fp32=('E-Af', 'E-Bf'), E_gga=('E-Ag', 'E-Bg'), E0=('E0-A', 'E0-B'),
                             self_fp32=('self-Af', 'self-Bf'), self_gga=('self-Ag', 'self-Bg')).items():
        L[nm], h = rate(ra, rb)
        if nm == 'T_fp32':
            both = [h[2 * i] and h[2 * i + 1] for i in range(len(R))]; lo, hi = wilson(sum(both), len(both))
            L['T_fp32_both_dirs'] = dict(k=sum(both), n=len(both), rate=sum(both) / max(len(both), 1), wilson_lo=lo, wilson_hi=hi)
            hf = h
        if nm == 'T_gga': hg = h
    dd = [int(x) - int(y) for x, y in zip(hf, hg)]; m = sum(dd) / len(dd); sd = (sum((x - m) ** 2 for x in dd) / max(len(dd) - 1, 1)) ** .5
    L['fp32_minus_gga'] = dict(diff=m, se_naive=sd / math.sqrt(len(dd)), n=len(dd), discordant_fp32_only=dd.count(1), discordant_gga_only=dd.count(-1))
    neu = [r['res'][lg]['neutral']['ans'] for r in R]
    L['neutral_emits_donor'] = sum(a_ in (r['f']['A'], r['f']['B']) for a_, r in zip(neu, R)); L['neutral_eq_fC'] = sum(a_ == r['f']['C'] for a_, r in zip(neu, R))
    L['T_fp32_eq_fC'] = sum(r['res'][lg][x]['ans'] == r['f']['C'] for r in R for x in ('T-Af', 'T-Bf'))
    L['T_gga_eq_fC'] = sum(r['res'][lg][x]['ans'] == r['f']['C'] for r in R for x in ('T-Ag', 'T-Bg'))
    L['sham_follow'] = dict(fp32=sum(r['res'][lg]['sham-f']['ans'] == r['f']['A'] for r in R), gga=sum(r['res'][lg]['sham-g']['ans'] == r['f']['A'] for r in R), n=len(R))
    import re
    def contains(row, tgt): return sum(any(int(z) == r['f'][tgt] for z in re.findall(r'-?\d+', r['res'][lg][row]['text'])) for r in R)
    L['contains_any_int'] = {nm: (contains(a_, 'A') + contains(b_, 'B')) / (2 * len(R)) for nm, (a_, b_) in dict(
        T_fp32=('T-Af', 'T-Bf'), T_gga=('T-Ag', 'T-Bg'), E_fp32=('E-Af', 'E-Bf'), E_gga=('E-Ag', 'E-Bg'), E0=('E0-A', 'E0-B')).items()}   # descriptive only
    L['no_answer'] = {x: sum(r['res'][lg][x]['ans'] is None for r in R) for x in R[0]['res'][lg]}
    # logit reading: mean log-prob of the first token of f(donor) vs f(C) at the answer start (T rows)
    L['T_fp32_lp_first_tok'] = dict(donor=sum(r['res'][lg][x]['cand_lp'][x[2]] for r in R for x in ('T-Af', 'T-Bf')) / (2 * len(R)),
                                    recipient=sum(r['res'][lg][x]['cand_lp']['C'] for r in R for x in ('T-Af', 'T-Bf')) / (2 * len(R)))
    J['lags'][lg] = L
ck = {}
for r in R:
    for k, v in r['checks'].items():
        if isinstance(v, bool): ck.setdefault(k, [0, 0]); ck[k][0] += v; ck[k][1] += 1
J['checks_true_of_n'] = ck
J['gga_enc_relerr_mean'] = sum(r['checks']['gga_enc_relerr_mean'] for r in R) / len(R)
fs = [r['checks']['gga_first_step_relerr'] for r in R if 'gga_first_step_relerr' in r['checks']]
J['gga_first_step_relerr_max'] = max(max(x.values()) for x in fs) if fs else None
sec = [r['prefill_s'] + r['donor_s'] + r['probe_s'] for r in R]
J['gpu_s'] = dict(mean=sum(sec) / len(sec), max=max(sec), prefill=sum(r['prefill_s'] for r in R) / len(R), donor=sum(r['donor_s'] for r in R) / len(R),
                  probe=sum(r['probe_s'] for r in R) / len(R), wall_mean=sum(r['wall_s'] for r in R) / len(R), peak_gib=max(r['peak_gib'] for r in R))
led = bytes116.Ledger(json.load(open(resf))['model'])
nmax = max(r['pre']['t'] + r['Ln'] + r['lag'] + 40 for r in R)
gb = R[0]['checks']['gga_bytes_per_row']
J['bytes'] = dict(n_tokens_max=nmax, kv3=led.kv(3, nmax), fixed_fp32=led.fixed, total_fp32=led.kv(3, nmax) + led.fixed,
                  gga_store=gb, total_gga=led.kv(3, nmax) + led.fixed - 50331648 + gb, cap=144.83e6)
lag0 = J['lags']['lag0']; lagL = J['lags'][lags[-1]]
J['gates'] = dict(
    zero_lag_fp32_lb=dict(value=lag0['T_fp32']['wilson_lo'], pass_=lag0['T_fp32']['wilson_lo'] > 0.20),
    explicit=dict(values={f'{lg}_{nm}': J['lags'][lg][nm]['rate'] for lg in lags for nm in ('E_fp32', 'E_gga')},
                  pass_=all(J['lags'][lg][nm]['rate'] >= 0.80 for lg in lags for nm in ('E_fp32', 'E_gga'))),
    eligible=dict(value=info.get('eligible'), pass_=(info.get('eligible') or 0) >= 1024),
    gpu_s=dict(value=J['gpu_s']['mean'], max=J['gpu_s']['max'], pass_=J['gpu_s']['mean'] <= 200))
json.dump(J, open(out, 'w'), indent=1)
print(json.dumps(J['gates'], indent=1)); print(json.dumps({lg: {k: v for k, v in L.items()} for lg, L in J['lags'].items()}, indent=1))
print(json.dumps(dict(checks=ck, gpu_s=J['gpu_s'], bytes=J['bytes'], enc=J['gga_enc_relerr_mean'], first=J['gga_first_step_relerr_max'])))
