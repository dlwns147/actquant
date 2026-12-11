"""E-0028 analysis: paired EM gaps, reversal S with simultaneous paired 95% bootstrap bounds, exposure ratio, figures.
Fix round 1: quantized arms from results/rows_v1/ (frozen FP16 donors, prereg selector; native rows carried over from rows/), fp16 from rows/.
Reads results/rows_v1/{key_rich,key_lean}.jsonl + results/rows/fp16.jsonl; writes results/{summary.json,metrics.json,per_unit.jsonl,per_item.csv,figures/*,figures.yaml}."""
import json, collections, statistics as st, random, os, csv, sys
E = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/'; R = E + 'results/'
RV = (sys.argv[1] if len(sys.argv) > 1 else 'rows_v3') + '/'   # fix round 3: rows_v3 = destination-aware donors (e0028_swap4)
d = collections.defaultdict(dict)
for a in ['key_rich', 'key_lean', 'fp16']:
    for l in open(R + ('rows/' if a == 'fp16' else RV) + a + '.jsonl'):
        r = json.loads(l); d[(a, r['layout'])][r['item_id']] = r
items = sorted(d[('key_lean', 'native')], key=lambda s: int(s.split('-')[1]))
assert all(set(d[(a, L)]) == set(items) for a in ['key_rich', 'key_lean'] for L in ['native', 'apart', 'together']) and len(items) == 100
# same prompt across arms/layouts
assert all(len({d[(a, L)][i]['prompt_hash'] for a in ['key_rich', 'key_lean'] for L in ['native', 'apart', 'together']} | {d[('fp16', 'native')][i]['prompt_hash']}) == 1 for i in items)
# donors frozen: same layer-0 donor list (and same per-layer donors in the donors file) for both arms and both swap layouts
DON = {json.loads(l)['item_id']: json.loads(l)['donors'] for l in open(R + RV + 'donors.jsonl')}
assert all(d[(a, L)][i]['picks_layer0']['donors'] == DON[i][0] for a in ['key_rich', 'key_lean'] for L in ['apart', 'together'] for i in items), 'donors not frozen'
FILL = {json.loads(l)['item_id']: json.loads(l).get('fill') for l in open(R + RV + 'donors.jsonl')}
if all(FILL.values()):   # fix round 3: the together swap overwrote exactly the filler slots the destination-aware selector assumed
    assert all(d[(a, 'together')][i]['picks_layer0']['fill'] == FILL[i] for a in ['key_rich', 'key_lean'] for i in items), 'filler mismatch'
EM = {(a, L): [100.0 * d[(a, L)][i]['em'] for i in items] for a in ['key_rich', 'key_lean'] for L in ['native', 'apart', 'together']}
EM[('fp16', 'native')] = [100.0 * d[('fp16', 'native')][i]['em'] for i in items]
diff = {L: [x - y for x, y in zip(EM[('key_lean', L)], EM[('key_rich', L)])] for L in ['native', 'apart', 'together']}  # D = lean - rich, pp
Da, Dt = st.mean(diff['apart']), st.mean(diff['together']); S = min(Da, -Dt)
rng = random.Random(28); B = 20000; n = len(items); bs = []
for _ in range(B):
    ix = [rng.randrange(n) for _ in range(n)]
    bs.append((sum(diff['apart'][k] for k in ix) / n, sum(diff['together'][k] for k in ix) / n))
sa = st.pstdev([b[0] for b in bs]); stt = st.pstdev([b[1] for b in bs])
dev = sorted(max(abs(b[0] - Da) / sa if sa else 0, abs(b[1] - Dt) / stt if stt else 0) for b in bs); c = dev[int(0.95 * B) - 1]
La, Ua, Lt, Ut = Da - c * sa, Da + c * sa, Dt - c * stt, Dt + c * stt
S_lo, S_hi = min(La, -Ut), min(Ua, -Lt)
Sb = sorted(min(b[0], -b[1]) for b in bs); S_pct = (Sb[int(0.025 * B)], Sb[int(0.975 * B) - 1])
dn = st.mean(diff['native'])
expo = {a: [d[(a, 'together')][i]['ans_block_range_mean'] / d[(a, 'apart')][i]['ans_block_range_mean'] for i in items] for a in ['key_rich', 'key_lean']}
expo_max = {a: [st.mean(d[(a, 'together')][i]['ans_block_maxrange_per_layer']) / st.mean(d[(a, 'apart')][i]['ans_block_maxrange_per_layer']) for i in items] for a in ['key_rich', 'key_lean']}
first10 = {L: st.pstdev(diff[L][:10]) for L in ['apart', 'together']}
fail = {}
for a in ['key_rich', 'key_lean', 'fp16']:
    for L in (['native'] if a == 'fp16' else ['native', 'apart', 'together']):
        rs = [d[(a, L)][i] for i in items if not d[(a, L)][i]['em']]
        gaps = [r['first_wrong_token_logit_gap'] for r in rs if r['first_wrong_token_logit_gap'] is not None]
        fail[f'{a}/{L}'] = dict(n_fail=len(rs), n_with_wrong_token=len(gaps), median_first_wrong_gap=(st.median(gaps) if gaps else None),
                                mean_gen_tokens=st.mean(d[(a, L)][i]['gen_tokens'] for i in items), mean_gold_span_lp=st.mean(d[(a, L)][i]['gold_span_lp'] for i in items))
summ = dict(n_items=n, em_pct={f'{a}/{L}': st.mean(v) for (a, L), v in EM.items()}, D_native=dn, D_apart=Da, D_together=Dt, S=S,
            simultaneous_c=c, D_apart_ci95_simul=[La, Ua], D_together_ci95_simul=[Lt, Ut], S_lower95=S_lo, S_upper95=S_hi, S_percentile_ci95=list(S_pct),
            exposure_ratio_mean={a: st.mean(v) for a, v in expo.items()}, exposure_ratio_min={a: min(v) for a, v in expo.items()}, exposure_ratio_max={a: max(v) for a, v in expo.items()},
            exposure_maxrange_ratio_mean={a: st.mean(v) for a, v in expo_max.items()}, first10_sd_paired_diff=first10, failures=fail,
            memory_gib={a: d[(a, 'native')][items[0]]['memory_gib'] for a in ['key_rich', 'key_lean']}, config_hash={a: d[(a, 'native')][items[0]]['config_hash'] for a in ['key_rich', 'key_lean']},
            bootstrap=dict(B=B, seed=28, method='joint item resampling of (D_apart, D_together); max-|z| simultaneous band'))
EXPOSED = st.mean(expo['key_lean']) >= 2
summ['kill_row_applicable'] = EXPOSED
summ['exposure_first10'] = json.load(open(R + RV + 'exposure_first10.json'))
summ['n_moved_mean'] = {a: st.mean(st.mean(d[(a, L)][i]['n_moved_per_layer']) for L in ['apart', 'together'] for i in items) for a in ['key_rich', 'key_lean']}
json.dump(summ, open(R + 'summary.json', 'w'), indent=1)
# metrics.json: S bounds stored as key_lean=[bound], key_rich=[0.0] so the engine's (group - vs) equals the bound
json.dump({'reversal_S_lower95': {'key_lean': [S_lo], 'key_rich': [0.0]},
           'reversal_S_upper95_if_exposed': ({'key_lean': [S_hi], 'key_rich': [0.0]} if EXPOSED else {'key_lean': [float('nan')], 'key_rich': [float('nan')]}),
           'exposure_ratio': {'key_lean': [st.mean(expo['key_lean'])], 'key_rich': [st.mean(expo['key_rich'])]}}, open(R + 'metrics.json', 'w'), indent=1)
json.dump({'reversal_S_lower95': 'AGGREGATE: simultaneous 95% lower bound of S (pp) from joint item bootstrap; key_lean=[bound], key_rich=[0.0] so (group - vs) = bound',
           'reversal_S_upper95_if_exposed': 'AGGREGATE: simultaneous 95% upper bound of S (pp); only applicable when mean exposure_ratio >= 2, else marked inapplicable',
           'exposure_ratio': 'AGGREGATE: mean over 100 items of the per-item answer-block key range ratio, together / apart',
           'per_unit.jsonl': 'ITEM-LEVEL: S rows carry per-item exact match (pp) on the binding side of S (kind=item_em), not the bound; em_<layout> rows carry every item x arm x layout exact match'},
          open(R + 'metrics_labels.json', 'w'), indent=1)
# per_unit: per item; S rows use the binding-side (apart layout, since D_apart <= -D_together) paired EM in pp
bind = 'apart' if Da <= -Dt else 'together'; sgn = 1 if bind == 'apart' else -1
with open(R + 'per_unit.jsonl', 'w') as f:
    for m in ['reversal_S_lower95', 'reversal_S_upper95_if_exposed']:
        for k, i in enumerate(items):
            lv, rv = EM[('key_lean', bind)][k], EM[('key_rich', bind)][k]
            if sgn < 0: lv, rv = rv, lv
            if m == 'reversal_S_upper95_if_exposed' and not EXPOSED: lv = rv = float('nan')   # inapplicable (exposure < 2): NaN = no verdict
            for g, v in (('key_lean', lv), ('key_rich', rv)):
                f.write(json.dumps(dict(metric=m, group=g, unit=i, value=v, kind='item_em', note=('INAPPLICABLE: exposure_ratio < 2, value is NaN (no verdict)' if (m == 'reversal_S_upper95_if_exposed' and not EXPOSED) else f'item-level exact match (pp), {bind} layout (binding side of S); NOT the aggregate bound'))) + '\n')
    for L in ['native', 'apart', 'together']:
        for a in ['key_lean', 'key_rich']:
            for k, i in enumerate(items): f.write(json.dumps(dict(metric=f'em_{L}', group=a, unit=i, value=EM[(a, L)][k], kind='item_em')) + '\n')
    for a in ['key_lean', 'key_rich']:
        for k, i in enumerate(items): f.write(json.dumps(dict(metric='exposure_ratio', group=a, unit=i, value=expo[a][k])) + '\n')
with open(R + 'per_item.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item', 'fp16_em'] + [f'{a}_{L}_em' for a in ['key_rich', 'key_lean'] for L in ['native', 'apart', 'together']] + ['exposure_key_lean', 'exposure_key_rich'])
    for k, i in enumerate(items):
        w.writerow([i, EM[('fp16', 'native')][k] / 100] + [EM[(a, L)][k] / 100 for a in ['key_rich', 'key_lean'] for L in ['native', 'apart', 'together']] + [expo['key_lean'][k], expo['key_rich'][k]])
# figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs(R + 'figures', exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 3.6)); Ls = ['native', 'apart', 'together']; w = 0.12
def wilson(p, n=100, z=1.96):
    p /= 100; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / (1 + z * z / n); return 100 * (p - (c - h)), 100 * ((c + h) - p)
for j, (a, col) in enumerate([('key_rich', 'tab:blue'), ('key_lean', 'tab:orange')]):
    ys = [st.mean(EM[(a, L)]) for L in Ls]; er = list(zip(*[wilson(y) for y in ys]))
    ax.errorbar([x + (j - 0.5) * 2 * w for x in range(3)], ys, yerr=er, fmt='o', color=col, capsize=3, label={'key_rich': 'key_rich (K4 V4)', 'key_lean': 'key_lean (K2 V4)'}[a])
ax.axhline(st.mean(EM[('fp16', 'native')]), color='k', ls='--', lw=1, label='FP16 (native)')
ax.set_xticks(range(3)); ax.set_xticklabels(['native (no swap)', 'apart', 'together']); ax.set_ylabel('exact match (%), 100 items'); ax.set_ylim(0, 102)
ax.set_title('Exact match by key layout, Qwen3-8B, 5.76 GiB'); ax.legend(fontsize=8, loc='lower right'); fig.tight_layout(); fig.savefig(R + 'figures/em_by_layout.png', dpi=110); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(expo['key_lean'], bins=20, color='tab:orange', alpha=0.8, label='mean block range ratio (key_lean)')
ax.hist(expo_max['key_lean'], bins=20, color='tab:gray', alpha=0.6, label='max-channel range ratio (key_lean)')
for t, lab in [(1.5, 'void below 1.5'), (2.0, 'required 2.0')]: ax.axvline(t, color='r' if t == 2 else 'k', ls='--', lw=1); ax.text(t, ax.get_ylim()[1] * 0.9, ' ' + lab, fontsize=7)
ax.set_xlabel('answer-block key range, together / apart (ratio)'); ax.set_ylabel('items (of 100)'); ax.set_title('Exposure achieved by the swap'); ax.legend(fontsize=7, loc='center right')
fig.tight_layout(); fig.savefig(R + 'figures/exposure_ratio.png', dpi=110); plt.close(fig)
open(R + 'figures.yaml', 'w').write(f"""- file: figures/em_by_layout.png
  title: Exact match of the two byte-matched allocations in each key layout
  caption: 100 synthetic json_kv items at about 16K tokens, one greedy run each; points = exact match, bars = 95% Wilson interval; y axis starts at 0; dashed line = unquantized FP16 (native layout only).
  how_to_read: "Gap key_lean minus key_rich in points: native {dn:+.0f}, apart {Da:+.0f}, together {Dt:+.0f}. A reversal would need key_lean above key_rich in apart and below it in together."
  claim: C-0113
- file: figures/exposure_ratio.png
  title: How much the swap widened the answer block's key range
  caption: Per item, the answer block's key range (rotated basis, averaged over layers, KV heads and channels) in the together layout divided by the same block in the apart layout; grey = largest-channel variant.
  how_to_read: "Mean ratio {st.mean(expo['key_lean']):.3f} (range {min(expo['key_lean']):.3f}-{max(expo['key_lean']):.3f}); max-channel variant mean {st.mean(expo_max['key_lean']):.3f}. The prereg requires 2.0; below 1.5 the swap counts as no material exposure."
  claim: C-0113
""")
print(json.dumps({k: v for k, v in summ.items() if k != 'failures'}, indent=1))
