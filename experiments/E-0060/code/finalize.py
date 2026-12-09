"""E-0060 finalize: pair the gs15 rows (e0013_score2.py output, <raw>/<run>/<cfg>.jsonl) with the stored A100 rows by
(config, task, cluster) and write, under <outdir>:
  per_unit.jsonl  metric "score": group "<cfg>|a100" and "<cfg>|gs15", unit "<task>|<cluster>", by {task, config, stack}
                  metric "agree" (same score), "text_identical", "genids_identical" (E-0022 rows only), "top1_equal", "top20_overlap"
                  (first generated token): group "<cfg>", by {task, config}
  outputs.jsonl   per item and config: both outputs, scores, generated-token counts, gen_ids identity, first divergent token
                  position, first-token top-20 ids / logits of both stacks, top-1 / top-2 margin of both, logit differences on shared ids
  metrics.json    per task x config: n, accuracy a100 / gs15, difference gs15 - a100, paired 95% interval (binary: Tango score
                  interval for paired proportions + exact McNemar p; continuous: paired bootstrap, seed 60001, 10,000 draws), item
                  agreement, output identity, gen_ids identity, top-1 / top-20 agreement; `within` = interval holds 0 and |diff| <= 0.02
                  (prereg threshold), plus pooled-over-config rows per task.
  python3 finalize.py <outdir> <raw dir> [--expect N]   (expect: items per (cfg, task); 0 = no check)"""
import argparse, collections, glob, json, math, os, random, sys
ap = argparse.ArgumentParser(); ap.add_argument('outdir'); ap.add_argument('raw'); ap.add_argument('--expect', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
E22 = '/SSD/actquant_rloop/work/rloop/experiments/E-0022/results/p1'; F16 = '/SSD/actquant_rloop/E-0053/a100/fp16_50'
TASKS22 = ['json_kv', 'kilt_hotpotqa', 'kilt_nq', 'icl_banking77']; TASKS16 = ['icl_banking77', 'icl_clinic150']
CFG22 = ['knap7', 'band_5.762_00', 'band_5.762_01', 'band_5.762_02']

# ---- stored rows
ST = {}
for c in CFG22:
    for x in open(f'{E22}/{c}.jsonl'):
        r = json.loads(x)
        if r['task'] in TASKS22: ST[(c, r['task'], r['cluster'])] = r
for t in TASKS16:
    for x in open(f'{F16}/{t}.jsonl'):
        r = json.loads(x); ST[('fp16', t, f'h50:{r["i"]}')] = r
# ---- gs15 rows
GS = {}; runs = collections.defaultdict(list)
for f in sorted(glob.glob(f'{a.raw}/*/*.jsonl')):
    for x in open(f):
        r = json.loads(x); k = (r['cfg'], r['task'], r['cluster'])
        assert k not in GS, f'duplicate gs15 row {k} in {f}'
        GS[k] = r; runs[os.path.basename(os.path.dirname(f))].append(r['cfg'])
pairs = sorted(k for k in GS if k in ST)
unpaired = [k for k in GS if k not in ST]
assert not unpaired, f'gs15 rows without a stored row: {unpaired[:3]}'
cnt = collections.Counter((k[0], k[1]) for k in pairs)
if a.expect:
    want = {(c, t): a.expect for c in CFG22 for t in TASKS22}
    want.update({('fp16', t): min(a.expect, 50) for t in TASKS16})
    short = {f'{c}|{t}': (cnt.get((c, t), 0), n) for (c, t), n in want.items() if cnt.get((c, t), 0) != n}
    assert not short, f'incomplete: {short}'

def first_div(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v: return i
    return None if len(x) == len(y) else min(len(x), len(y))
def lsm_top(ids, lg, tid):  # log-softmax of token tid over the top-20 set (renormalised)
    if tid not in ids: return None
    m = max(lg); z = m + math.log(sum(math.exp(v - m) for v in lg)); return lg[ids.index(tid)] - z

OUT, PU = [], []
for k in pairs:
    c, t, cl = k; s, g = ST[k], GS[k]; u = f'{t}|{cl}'; by = dict(task=t, config=c)
    rec = dict(cfg=c, task=t, cluster=cl, answer=g.get('answer'), score_a100=float(s['score']), score_gs15=float(g['score']),
               metric=g['metric'], parsed_a100=s.get('parsed_output'), parsed_gs15=g.get('parsed_output'),
               output_a100=s['output'], output_gs15=g['output'], ntok_a100=s.get('generated_tokens'), ntok_gs15=g['generated_tokens'],
               context_tokens=g['context_tokens'], input_sha256_equal=s['input_sha256'] == g['input_sha256'],
               text_identical=s['output'] == g['output'])
    if 'gen_ids' in s:
        si, gi = s['top20_ids'], g['top20_ids']; sl, gl = s['top20_logits'], g['top20_logits']
        shared = [i for i in si if i in gi]
        rec.update(genids_identical=s['gen_ids'] == g['gen_ids'], first_divergent_pos=first_div(s['gen_ids'], g['gen_ids']),
                   top1_a100=si[0], top1_gs15=gi[0], top1_equal=si[0] == gi[0], top20_overlap=len(shared) / 20,
                   margin_a100=sl[0] - sl[1], margin_gs15=gl[0] - gl[1],
                   dlogit_shared_maxabs=max(abs(gl[gi.index(i)] - sl[si.index(i)]) for i in shared),
                   dlogit_top1=(gl[gi.index(si[0])] - sl[0]) if si[0] in gi else None,
                   lp_top1_a100_top20norm=lsm_top(si, sl, si[0]), lp_top1_gs15_top20norm=lsm_top(gi, gl, si[0]),
                   top20_ids_a100=si, top20_logits_a100=sl, top20_ids_gs15=gi, top20_logits_gs15=gl,
                   gen_ids_a100=s['gen_ids'], gen_ids_gs15=g['gen_ids'])
    OUT.append(rec)
    for st, v in (('a100', rec['score_a100']), ('gs15', rec['score_gs15'])):
        PU.append(dict(metric='score', group=f'{c}|{st}', unit=u, value=v, by=dict(by, stack=st)))
    PU.append(dict(metric='agree', group=c, unit=u, value=float(rec['score_a100'] == rec['score_gs15']), by=by))
    PU.append(dict(metric='text_identical', group=c, unit=u, value=float(rec['text_identical']), by=by))
    if 'genids_identical' in rec:
        for m in ('genids_identical', 'top1_equal', 'top20_overlap'):
            PU.append(dict(metric=m, group=c, unit=u, value=float(rec[m]), by=by))

# ---- intervals
Z = 1.959963984540054
def tango(b, cc, n):
    """95% score interval for d = (cc - b) / n (paired proportions; b = a100 right & gs15 wrong, cc = a100 wrong & gs15 right)."""
    def score(d):
        pa = 2 * n; pb = -b - cc + (2 * n - cc + b) * d; pc = -b * d * (1 - d)
        q21 = (math.sqrt(max(pb * pb - 4 * pa * pc, 0)) - pb) / (2 * pa); den = n * (2 * q21 + d * (1 - d))
        num = cc - b - n * d
        return 0.0 if den <= 0 and num == 0 else (math.copysign(math.inf, num) if den <= 0 else num / math.sqrt(den))
    dh = (cc - b) / n
    def solve(lo, hi, upper):
        for _ in range(200):
            mid = (lo + hi) / 2; inside = abs(score(mid)) <= Z
            if upper: lo, hi = (mid, hi) if inside else (lo, mid)
            else: lo, hi = (lo, mid) if inside else (mid, hi)
        return (lo + hi) / 2
    up = 1.0 if abs(score(1 - 1e-12)) <= Z else solve(dh, 1 - 1e-12, True)
    lo = -1.0 if abs(score(-1 + 1e-12)) <= Z else solve(-1 + 1e-12, dh, False)
    return [lo, up]
def mcnemar_exact(b, cc):
    m = b + cc
    if m == 0: return 1.0
    k = min(b, cc); p = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return min(1.0, 2 * p)
def boot(d, seed=60001, B=10000):
    rng = random.Random(seed); n = len(d); ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [ms[int(0.025 * B)], ms[int(0.975 * B) - 1]]
def summarize(rs):
    n = len(rs); x = [r['score_a100'] for r in rs]; y = [r['score_gs15'] for r in rs]
    binary = all(v in (0.0, 1.0) for v in x + y); diff = (sum(y) - sum(x)) / n
    row = dict(n=n, acc_a100=sum(x) / n, acc_gs15=sum(y) / n, diff=diff, binary=binary,
               item_agreement=sum(u == v for u, v in zip(x, y)) / n, text_identity=sum(r['text_identical'] for r in rs) / n,
               input_sha256_equal=sum(r['input_sha256_equal'] for r in rs) / n,
               mean_ntok_a100=sum(r['ntok_a100'] or 0 for r in rs) / n, mean_ntok_gs15=sum(r['ntok_gs15'] for r in rs) / n)
    if binary:
        b = sum(1 for u, v in zip(x, y) if u == 1 and v == 0); cc = sum(1 for u, v in zip(x, y) if u == 0 and v == 1)
        row.update(a100_only=b, gs15_only=cc, ci95=tango(b, cc, n), ci_method='Tango score (paired)', mcnemar_exact_p=mcnemar_exact(b, cc))
    else:
        row.update(ci95=boot([v - u for u, v in zip(x, y)]), ci_method='paired bootstrap seed 60001 B=10000')
    if all('genids_identical' in r for r in rs):
        row.update(genids_identity=sum(r['genids_identical'] for r in rs) / n, top1_agreement=sum(r['top1_equal'] for r in rs) / n,
                   top20_overlap_mean=sum(r['top20_overlap'] for r in rs) / n,
                   dlogit_top1_mean_abs=sum(abs(r['dlogit_top1']) for r in rs if r['dlogit_top1'] is not None) / max(1, sum(r['dlogit_top1'] is not None for r in rs)),
                   dlogit_shared_maxabs_median=sorted(r['dlogit_shared_maxabs'] for r in rs)[n // 2])
    row['within'] = bool(row['ci95'][0] <= 0 <= row['ci95'][1] and abs(diff) <= 0.02 + 1e-12)
    return row
G = collections.defaultdict(list)
for r in OUT: G[(r['task'], r['cfg'])].append(r)
TAB = {f'{t}|{c}': summarize(rs) for (t, c), rs in sorted(G.items())}
POOL = {}
for t in sorted({r['task'] for r in OUT}):
    rs = [r for r in OUT if r['task'] == t and r['cfg'] != 'fp16']
    if rs: POOL[f'{t}|pooled_4cfg'] = summarize(rs)
M = dict(table=TAB, pooled=POOL, n_pairs=len(OUT), runs={k: sorted(set(v)) for k, v in runs.items()},
         all_within=all(v['within'] for v in TAB.values()), cells_out=[k for k, v in TAB.items() if not v['within']])
json.dump(M, open(f'{a.outdir}/metrics.json', 'w'), indent=1)
with open(f'{a.outdir}/per_unit.jsonl', 'w') as f:
    for r in PU: f.write(json.dumps(r) + '\n')
with open(f'{a.outdir}/outputs.jsonl', 'w') as f:
    for r in OUT: f.write(json.dumps(r) + '\n')
print(f'[finalize] {len(OUT)} pairs; cells {len(TAB)}; all_within={M["all_within"]}; out={M["cells_out"]}')
for k, v in TAB.items():
    print(f'  {k:32s} n={v["n"]:3d} a100={v["acc_a100"]:.3f} gs15={v["acc_gs15"]:.3f} diff={v["diff"]:+.3f} ci=[{v["ci95"][0]:+.3f},{v["ci95"][1]:+.3f}] '
          f'agree={v["item_agreement"]:.2f} text={v["text_identity"]:.2f} ids={v.get("genids_identity", float("nan")):.2f} '
          f'top1={v.get("top1_agreement", float("nan")):.2f} top20={v.get("top20_overlap_mean", float("nan")):.2f} within={v["within"]}')
