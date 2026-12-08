"""E-0015 (rloop): agreement decomposition of E-0012 shuffle outputs. CPU only, reads E-0012's locked raw files.
    python3 e0015_decompose.py <E-0012 results dir> <E-0015 results dir>
Step 0 schema record, known-answer fixtures, per-item SC/SW/D/INV decomposition, reconstruction of E-0012's agreement,
paired item bootstrap (2000, seed 0), C-0050 / C-0049 / C-0051 analyses, logit readings, parser audit, figures."""
import csv, hashlib, itertools, json, os, random, sys
from collections import Counter
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True); os.makedirs(f'{OUT}/figures', exist_ok=True)
BUD = ['4.548', '5.155', '5.357', '5.762']; ARMS = ('knap', 's0le'); NB = 2000; TARGETS = ('5.155', '5.762')

# ---------------------------------------------------------------- decomposition core
def decompose(preds, gold, valid=None, norm=None):
    """preds: list of answers for one item/arm (one per shuffle); valid: bool per shuffle (E-0012 parser);
    norm: normalized raw string per shuffle (for INV_same). Returns shares over all unordered pairs."""
    m = len(preds); valid = valid if valid is not None else [True] * m; norm = norm if norm is not None else [str(p) for p in preds]
    c = Counter()
    pairs = list(itertools.combinations(range(m), 2))
    for x, y in pairs:
        if valid[x] and valid[y]:
            if preds[x] == preds[y]: c['SC' if preds[x] == gold else 'SW'] += 1
            else: c['D'] += 1
        else:
            c['INV'] += 1
            if (not valid[x]) and (not valid[y]) and norm[x] == norm[y]: c['INV_same'] += 1
            else: c['INV_other'] += 1
    n = len(pairs); r = {k: c[k] / n for k in ('SC', 'SW', 'D', 'INV', 'INV_same', 'INV_other')}
    assert abs(r['SC'] + r['SW'] + r['D'] + r['INV'] - 1) < 1e-12
    return r

def reconstruct(r, convention):
    if convention == 'exclude_invalid':
        den = 1 - r['INV']; return (r['SC'] + r['SW']) / den if den > 0 else float('nan')
    if convention == 'count_identical_invalid': return r['SC'] + r['SW'] + r['INV_same']
    raise ValueError(convention)

def ols(y, x):
    X = np.column_stack([np.ones_like(x), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None); return b  # (beta0, beta1)

# ---------------------------------------------------------------- known-answer fixtures (must pass before real data)
fx = {}
r1 = decompose(['A', 'A', 'B'], 'A'); r1r = decompose(['B', 'A', 'A'], 'A')
r2 = decompose(['B', 'B', 'A'], 'A'); r2r = decompose(['A', 'B', 'B'], 'A')
ok1 = all(abs(a - b) < 1e-12 for a, b in ((r1['SC'], 1 / 3), (r1['SW'], 0), (r1['D'], 2 / 3), (r2['SC'], 0), (r2['SW'], 1 / 3), (r2['D'], 2 / 3)))
ok1 &= r1 == r1r and r2 == r2r and abs(reconstruct(r1, 'count_identical_invalid') - 1 / 3) < 1e-12 and abs(reconstruct(r2, 'count_identical_invalid') - 1 / 3) < 1e-12
fx['fixture1_AAB_BBA'] = dict(passed=bool(ok1), AAB=r1, BBA=r2)
r3 = decompose(['A', None, None], 'A', valid=[True, False, False], norm=['A', 'zz', 'zz'])
ok2 = abs(r3['INV'] - 1) < 1e-12 and abs(r3['INV_same'] - 1 / 3) < 1e-12 and np.isnan(reconstruct(r3, 'exclude_invalid')) \
      and abs(reconstruct(r3, 'count_identical_invalid') - 1 / 3) < 1e-12
fx['fixture2_A_INV_INV'] = dict(passed=bool(ok2), components=r3, exclude_invalid='nan (no valid pair)', count_identical_invalid=reconstruct(r3, 'count_identical_invalid'))
g = np.random.default_rng(123); dfid = g.uniform(-0.5, 0.5, 200); b0, b1 = ols(dfid.copy(), dfid)
ok3 = abs(b1 - 1) < 1e-9 and abs(b0) < 1e-9
fx['fixture3_planted_fp16'] = dict(passed=bool(ok3), beta0=float(b0), beta1=float(b1))
json.dump(fx, open(f'{OUT}/fixtures.json', 'w'), indent=1)
assert ok1 and ok2 and ok3, fx
print('[e0015] fixtures passed', flush=True)

# ---------------------------------------------------------------- load E-0012 raw rows
D = {(w, b): {(r['seed'], r['j']): r for r in map(json.loads, open(f'{SRC}/raw/{w}_{b}.jsonl'))} for b in BUD for w in ARMS}
keys = sorted(set.intersection(*[set(v) for v in D.values()]), key=lambda k: (k[1], k[0]))
man = json.load(open(f'{SRC}/manifest.json'))
fam = {k: D[('knap', '5.155')][k]['fam'] for k in keys}

# ---------------------------------------------------------------- gold-record positions: rebuild with the locked generator, verify by prompt hash
CATS = {
 'animal': 'dog cat horse cow sheep goat tiger lion bear wolf fox rabbit deer monkey zebra camel donkey mouse elephant giraffe'.split(),
 'fruit': 'apple banana orange grape lemon cherry peach pear plum mango melon kiwi lime apricot papaya coconut fig guava berry date'.split(),
 'color': 'red blue green yellow purple orange pink brown black white gray violet indigo maroon teal navy beige crimson cyan magenta'.split(),
 'tool': 'hammer wrench saw drill chisel pliers screwdriver shovel rake axe file clamp level ladder knife scissors spanner trowel hoe mallet'.split(),
 'country': 'France Germany Spain Italy Japan China India Brazil Canada Mexico Egypt Kenya Norway Sweden Peru Chile Greece Turkey Poland Ireland'.split(),
 'body': 'arm leg hand foot head neck knee elbow shoulder finger toe ankle wrist chin nose ear eye lip tongue thumb'.split(),
 'vehicle': 'car bus truck train bicycle motorcycle boat ship plane tram van taxi scooter subway helicopter tractor yacht canoe jeep wagon'.split(),
 'instrument': 'piano guitar violin drum flute trumpet cello harp saxophone clarinet banjo tuba oboe organ accordion ukulele trombone harmonica xylophone bagpipe'.split(),
}
CATS['color'] = [w for w in CATS['color'] if w != 'orange']
LETTERS, VALUES = man['letters'], man['values']           # the single-token-filtered vocabularies E-0012 froze
def gen_prompt(seed, j):                                    # verbatim logic of e0012_shuffle.gen_prompt
    r = random.Random(f'e0012|{seed}|{j}'); f = 'cls' if j % 2 == 0 else 'kv'
    if f == 'cls':
        cats = sorted(CATS); labs = r.sample(LETTERS, len(cats)); cmap = dict(zip(cats, labs))
        qcat = r.choice(cats); items = []; held = None
        for c in cats:
            ws = r.sample(CATS[c], 9 if c == qcat else 8)
            if c == qcat: held, ws = ws[0], ws[1:]
            items += [f'Word: {w}\nLabel: {cmap[c]}' for w in ws]
        r.shuffle(items)
        return dict(fam='cls', items=items, query=f'Word: {held}\nLabel:', gold=cmap[qcat], gold_idx=None)
    ids = r.sample(range(1000, 10000), 240); vals = [r.choice(VALUES) for _ in ids]; t = r.randrange(240)
    items = [f'Record {i}: the code word is {v}.' for i, v in zip(ids, vals)]
    return dict(fam='kv', items=items, query=f'Question: What is the code word in Record {ids[t]}?\nAnswer:', gold=vals[t], gold_idx=t)
HEAD = {'cls': 'Each word below is labelled with the letter of its category. Label the last word the same way.\n\n',
        'kv': 'Below is a list of records. Answer the question with the code word only.\n\n'}
def render(p, order): return HEAD[p['fam']] + '\n\n'.join(p['items'][k] for k in order) + '\n\n' + p['query']
def orders(p, seed, j):
    n = len(p['items']); r = random.Random(f'ord|{seed}|{j}'); o0 = list(range(n)); o2 = o0[:]; r.shuffle(o2); o3 = o0[:]; r.shuffle(o3)
    return [o0, o0[::-1], o2, o3]
POS = {}; n_hash_ok = 0
for k in keys:
    p = gen_prompt(*k); O = orders(p, *k)
    sha = [hashlib.sha256(render(p, o).encode()).hexdigest()[:16] for o in O]
    assert sha == D[('knap', '5.155')][k]['sha'] and p['gold'] == D[('knap', '5.155')][k]['gold'], ('regenerated prompt differs', k)
    n_hash_ok += 1
    if p['fam'] == 'kv': POS[k] = [o.index(p['gold_idx']) for o in O]   # 0-based position of the gold record among 240
NREC = 240; quint = lambda pos: min(4, pos * 5 // NREC)                 # 0..4  (quintile 1..5)
print(f'[e0015] regenerated {n_hash_ok}/{len(keys)} prompts, all 4 order hashes match E-0012; kv positions for {len(POS)} items', flush=True)

# ---------------------------------------------------------------- Step 0 schema record
r0 = D[('knap', '5.155')][keys[0]]
schema = dict(
    generators={'cls': 'demonstration-order shuffle (64 labelled demos)', 'kv': 'document-order shuffle (240 records)'},
    n_items={'all': len(keys), 'cls': sum(fam[k] == 'cls' for k in keys), 'kv': sum(fam[k] == 'kv' for k in keys)},
    generator_seeds=[0, 1, 2], shuffles_per_item=4, extra_identical_repeat='order index 4 = repeat of order 0 (not used in agreement)',
    budgets_present=BUD, arms_present=list(ARMS), fp16_arm_present=False, damaged_arm_present=False,
    fields={'original_item_id': 'yes (seed, j)', 'permutation_id': 'yes (orders[].k, 0..3)',
            'raw_generated_tokens': 'yes: the whole output is one greedy argmax token (pred_id, decoded pred)',
            'parsed_answer': 'pred_id (E-0012 compares token ids; no further parser)', 'order_invariant_gold': 'yes (gold, gold_id); invariance verified by E-0012',
            'fp16_answer_same_permutation': 'NO -> C-0049 not estimable',
            'gold_document_position': 'not stored; reconstructed exactly from E-0012 locked generator (all 4 order SHA-256 prefixes match for every item)',
            'logits': 'partial: top1-minus-top2 log-prob margin and gold log-prob per shuffle; full logits not stored'},
    agreement_convention='E-0012 counts a pair as agreeing iff pred_id equal; it has no invalid category, so INV = 0 under its parser and '
                         'both conventions reduce to SC + SW with denominator 1',
    coverage_gaps=[dict(gap='FP16 (16-bit floating-point reference) arm absent from E-0012 outputs',
                        kind='missing arm (prereg Step 0: a missing arm is a coverage gap, not a missing field)',
                        consequence='C-0049 (FP16-fidelity adjustment) cannot be estimated from E-0012 outputs',
                        route='design review: thread returns to S1 to consider a rerun that adds an FP16 arm (prereg cites ~37 GPU-h, safeguard B7)',
                        preserved='all knapsack-vs-s0le two-arm comparisons remain valid; E-0012 did not need FP16 for its own primary ranking')],
    optional_arms_absent=['damaged arm: optional in the prereg ("any damaged arm"); absent, not a coverage gap, not manufactured'],
    missing_fields_disable=['C-0049 (no FP16 answers)', 'logit reading A (gold-minus-repeated-wrong gap needs the wrong token log-prob, only available when gold is runner-up)'])
json.dump(schema, open(f'{OUT}/step0_schema.json', 'w'), indent=1)

# ---------------------------------------------------------------- per-item components
COMP = ('SC', 'SW', 'D', 'INV', 'INV_same', 'INV_other')
ansset = {'cls': set(LETTERS), 'kv': set(VALUES)}
per = {}; rows = []
e12 = {(r['budget'], r['arm'], int(r['seed']), int(r['j'])): float(r['agreement']) for r in csv.DictReader(open(f'{SRC}/per_prompt.csv'))}
max_rec_err = 0.0
for b in BUD:
    for w in ARMS:
        for k in keys:
            rec = D[(w, b)][k]; o = rec['orders'][:4]
            preds = [x['pred_id'] for x in o]
            r = decompose(preds, rec['gold_id'])
            wrong = [x['pred_id'] for x in o if not x['ok']]
            wp = list(itertools.combinations(range(len(wrong)), 2))
            r.update(agree=reconstruct(r, 'count_identical_invalid'), acc=float(np.mean([x['ok'] for x in o])),
                     n_wrong=len(wrong), cond_repeat=(float(np.mean([wrong[x] == wrong[y] for x, y in wp])) if len(wrong) >= 2 else float('nan')),
                     n_off_vocab=sum(x['pred'].strip() not in ansset[rec['fam']] for x in o),
                     margin_mean=float(np.mean([x['margin'] for x in o])))
            max_rec_err = max(max_rec_err, abs(r['agree'] - e12[(b, w, k[0], k[1])]))
            per[(w, b, k)] = r
            rows.append(dict(budget=b, arm=w, seed=k[0], j=k[1], fam=rec['fam'], gold=rec['gold'],
                             preds='|'.join(x['pred'].strip() for x in o), **{c: r[c] for c in COMP}, agree=r['agree'], acc=r['acc'],
                             n_wrong=r['n_wrong'], cond_repeat=r['cond_repeat'], n_off_vocab=r['n_off_vocab'],
                             gold_pos='|'.join(map(str, POS[k])) if k in POS else ''))
with open(f'{OUT}/per_item_components.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

S12 = json.load(open(f'{SRC}/summary.json'))['designs']['primary_all_prompts_4_orders']
recon = {}
for b in BUD:
    for w in ARMS:
        mine = float(np.mean([per[(w, b, k)]['agree'] for k in keys])); rep = S12[b]['agreement'][w]
        recon[f'{w}_{b}'] = dict(reconstructed=mine, e0012_reported=rep, abs_err=abs(mine - rep))
recon['max_abs_err_mean'] = max(v['abs_err'] for v in recon.values()); recon['max_abs_err_per_item'] = max_rec_err
assert recon['max_abs_err_mean'] <= 1e-9 and max_rec_err <= 1e-9, recon
print(f'[e0015] reconstruction of E-0012 agreement: max |err| {recon["max_abs_err_mean"]:.2e} (means), {max_rec_err:.2e} (items)', flush=True)

# ---------------------------------------------------------------- paired item bootstrap
rng = np.random.default_rng(0)
def ci(x, bi): m = x[bi].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def excl0(c): return c[0] > 0 or c[1] < 0
QTY = ('SC', 'SW', 'D', 'INV', 'agree', 'acc')
def arm_arr(w, b, kk, q): return np.array([per[(w, b, k)][q] for k in kk], float)

res = {'reconstruction': recon}
for scope in ('all', 'cls', 'kv'):
    kk = [k for k in keys if scope == 'all' or fam[k] == scope]; bi_all = {}
    R = {}
    for b in BUD:
        bi = rng.integers(0, len(kk), (NB, len(kk))); bi_all[b] = bi
        d = {q: arm_arr('knap', b, kk, q) - arm_arr('s0le', b, kk, q) for q in QTY}
        d['one_minus_INV'] = -d['INV']
        out = {q: dict(knap=float(arm_arr('knap', b, kk, q).mean()), s0le=float(arm_arr('s0le', b, kk, q).mean()),
                       diff_knap_minus_s0le=float(d[q].mean()), ci95=ci(d[q], bi)) for q in QTY}
        out['one_minus_INV'] = dict(diff_knap_minus_s0le=float(d['one_minus_INV'].mean()), ci95=ci(d['one_minus_INV'], bi))
        # more stable arm and C-0050 quantities
        ag = out['agree']; sgn = 1 if ag['diff_knap_minus_s0le'] > 0 else -1
        ms = 'knap' if sgn > 0 else 's0le'
        exSW, exSC = sgn * d['SW'], sgn * d['SC']; exacc = sgn * d['acc']
        dSWmSC = d['SW'] - d['SC']   # fixed-direction descriptive contrast (knapsack minus s0le), defined at every budget
        defined = bool(excl0(ag['ci95']))
        out['C0050'] = dict(more_stable_arm_defined_by_prereg=defined,
                            primary_excess_SW_minus_SC=None,  # filled below only when the more stable arm is defined
                            descriptive_knap_minus_s0le_SW_minus_SC=float(dSWmSC.mean()), descriptive_knap_minus_s0le_SW_minus_SC_ci95=ci(dSWmSC, bi),
                            note=('more stable arm defined (agreement interval excludes 0); excess_* fields are oriented to it'
                                  if defined else 'more stable arm UNDEFINED (agreement interval contains 0): the registered primary metric is not '
                                  'estimable; excess_* fields below are oriented to the point-estimate winner and are descriptive only'),
                            more_stable_arm_point=ms,
                            excess_SW=float(exSW.mean()), excess_SW_ci95=ci(exSW, bi), excess_SC=float(exSC.mean()), excess_SC_ci95=ci(exSC, bi),
                            excess_SW_minus_SC=float((exSW - exSC).mean()), excess_SW_minus_SC_ci95=ci(exSW - exSC, bi),
                            excess_D=float((sgn * d['D']).mean()), excess_D_ci95=ci(sgn * d['D'], bi),
                            more_stable_minus_other_accuracy=float(exacc.mean()), more_stable_minus_other_accuracy_ci95=ci(exacc, bi))
        if defined: out['C0050']['primary_excess_SW_minus_SC'] = out['C0050']['excess_SW_minus_SC']
        # secondary: conditional repeat rate on items with >=2 wrong outputs in both arms
        cr = {w: arm_arr(w, b, kk, 'cond_repeat') for w in ARMS}; el = ~np.isnan(cr['knap']) & ~np.isnan(cr['s0le'])
        dcr = (cr['knap'] - cr['s0le'])[el]
        out['C0050']['cond_repeat'] = dict(knap_own_eligible=float(np.nanmean(cr['knap'])) if (~np.isnan(cr['knap'])).any() else None,
                                           s0le_own_eligible=float(np.nanmean(cr['s0le'])) if (~np.isnan(cr['s0le'])).any() else None,
                                           n_eligible_knap=int((~np.isnan(cr['knap'])).sum()), n_eligible_s0le=int((~np.isnan(cr['s0le'])).sum()),
                                           n_eligible_both=int(el.sum()),
                                           paired_diff_knap_minus_s0le=float(dcr.mean()) if el.any() else None,
                                           paired_ci95=(ci(dcr, rng.integers(0, el.sum(), (NB, el.sum()))) if el.sum() > 1 else None))
        out['n_items'] = len(kk)
        R[b] = out
    res[scope] = R

# ---------------------------------------------------------------- C-0051: position profile (kv) and generator contrast
kvk = [k for k in keys if fam[k] == 'kv']; clk = [k for k in keys if fam[k] == 'cls']
def pair_q_weights(k):
    """per pair: weights over the 5 quintiles (1 if same quintile, 1/2 each if split)."""
    q = [quint(p) for p in POS[k]]; W = []
    for x, y in itertools.combinations(range(4), 2):
        v = np.zeros(5); v[q[x]] += 0.5; v[q[y]] += 0.5; W.append(v)
    return np.array(W)                                          # (6, 5)
Wk = {k: pair_q_weights(k) for k in kvk}
def pair_agree(w, b, k): p = [x['pred_id'] for x in D[(w, b)][k]['orders'][:4]]; return np.array([p[x] == p[y] for x, y in itertools.combinations(range(4), 2)], float)
pos = {}
for b in BUD:
    # per item: numerator (weight * agree-difference) and weight per quintile; profile = sum num / sum weight over items
    num = np.array([Wk[k].T @ (pair_agree('knap', b, k) - pair_agree('s0le', b, k)) for k in kvk])   # (n, 5)
    den = np.array([Wk[k].sum(0) for k in kvk])
    numA = {w: np.array([Wk[k].T @ pair_agree(w, b, k) for k in kvk]) for w in ARMS}
    prof = num.sum(0) / den.sum(0)
    bi = rng.integers(0, len(kvk), (NB, len(kvk)))
    bprof = num[bi].sum(1) / den[bi].sum(1)                      # (NB, 5)
    mve = prof[1:4].mean() - prof[[0, 4]].mean(); bmve = bprof[:, 1:4].mean(1) - bprof[:, [0, 4]].mean(1)
    dkv = arm_arr('knap', b, kvk, 'agree') - arm_arr('s0le', b, kvk, 'agree'); dcl = arm_arr('knap', b, clk, 'agree') - arm_arr('s0le', b, clk, 'agree')
    bkv = dkv[rng.integers(0, len(kvk), (NB, len(kvk)))].mean(1); bcl = dcl[rng.integers(0, len(clk), (NB, len(clk)))].mean(1)
    pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    pos[b] = dict(quintile_profile_delta_agree=prof.tolist(), quintile_ci95=[pc(bprof[:, i]) for i in range(5)],
                  quintile_agree={w: (numA[w].sum(0) / den.sum(0)).tolist() for w in ARMS}, quintile_pair_weight=den.sum(0).tolist(),
                  middle_minus_edge=float(mve), middle_minus_edge_ci95=pc(bmve),
                  delta_agree_document_generator_kv=float(dkv.mean()), kv_ci95=pc(bkv),
                  delta_agree_demonstration_generator_cls=float(dcl.mean()), cls_ci95=pc(bcl),
                  abs_demo_generator_delta=float(abs(dcl.mean())),
                  generator_contrast_kv_minus_cls=float(dkv.mean() - dcl.mean()), generator_contrast_ci95=pc(bkv - bcl))
res['C0051_position'] = pos
res['C0051_status'] = dict(
    registered_position_assessment='NOT ESTIMATED: the prereg gates the position analysis on SAVED gold-document positions; E-0012 did not save them',
    quintile_profile_and_middle_minus_edge='EXPLORATORY: computed from positions reconstructed with E-0012\'s locked generator (all 4 order '
                                           'SHA-256 prefixes match for every item); reported as point estimates with 95% item-bootstrap intervals; '
                                           'an interval that includes 0 does not establish a flat profile',
    demonstration_generator_delta='registered and measurable (does not need positions): abs_demo_generator_delta per budget',
    generator_contrast='measurable (does not need positions); independent bootstraps of the two item sets, differenced')
res['C0049'] = 'not estimable: E-0012 stored no FP16 answers on the same permutations (Step 0); no fit was run on real data'

# ---------------------------------------------------------------- logit readings, raw tokens, parser audit
logit = {}; rw_tokens = {}; audit = []
for b in BUD:
    for w in ARMS:
        ms = {'correct': [], 'wrong': [], 'wrong_repeated': []}; gap_A = []; n_wrong_total = 0
        cnt = Counter()
        for k in keys:
            o = D[(w, b)][k]['orders'][:4]; wc = Counter(x['pred_id'] for x in o if not x['ok'])
            for x in o:
                ms['correct' if x['ok'] else 'wrong'].append(x['margin'])
                if not x['ok']:
                    n_wrong_total += 1
                    if wc[x['pred_id']] >= 2: ms['wrong_repeated'].append(x['margin'])
                    # reading A only computable when the gold is the runner-up: then top1 - gold = margin; otherwise unknown
                    top1_lp_lower_bound = x['gold_lp'] + x['margin']   # not exact unless gold is runner-up
                if x['pred'].strip().lower() == D[(w, b)][k]['gold'].lower() and not x['ok']:
                    audit.append(dict(budget=b, arm=w, item=k, k=x['k'], pred=x['pred'], gold=D[(w, b)][k]['gold']))
            for t, c in wc.items():
                if c >= 2: cnt[(D[(w, b)][k]['fam'], next(x['pred'] for x in o if x['pred_id'] == t).strip())] += 1
        logit[f'{w}_{b}'] = {kk: dict(n=len(v), mean_margin=(float(np.mean(v)) if v else None)) for kk, v in ms.items()}
        logit[f'{w}_{b}']['reading_A_gold_minus_repeated_wrong_gap'] = 'unavailable: wrong-token log-prob not stored (only top1-top2 margin and gold log-prob)'
        rw_tokens[f'{w}_{b}'] = [dict(fam=f, token=t, n_items=c) for (f, t), c in cnt.most_common(15)]
res['logit_reading_B_margin_by_output_type'] = logit
res['repeated_wrong_tokens_top15'] = rw_tokens
res['parser_token_mismatch_flags'] = dict(n=len(audit), items=audit[:50])
res['off_vocab_outputs'] = {f'{w}_{b}': int(sum(per[(w, b, k)]['n_off_vocab'] for k in keys)) for b in BUD for w in ARMS}
res['damaged_arm'] = 'none in E-0012'

# ---------------------------------------------------------------- SUPPLEMENTARY (not preregistered as primary): off-vocabulary outputs as INV
# E-0012's parser has no invalid category. Here an output is "valid" only if its stripped string is in the family's answer
# vocabulary (23 letters for cls, the code-word list for kv); invalid outputs with identical strings form INV_same.
sens = {}
for b in BUD:
    pi = {}
    for w in ARMS:
        for k in keys:
            rec = D[(w, b)][k]; o = rec['orders'][:4]
            valid = [x['pred'].strip() in ansset[rec['fam']] for x in o]
            pi[(w, k)] = decompose([x['pred_id'] for x in o], rec['gold_id'], valid=valid, norm=[x['pred'].strip() for x in o])
    sb = {}
    for scope in ('all', 'cls', 'kv'):
        kk = [k for k in keys if scope == 'all' or fam[k] == scope]
        bi = rng.integers(0, len(kk), (NB, len(kk)))
        arr = lambda w, f: np.array([f(pi[(w, k)]) for k in kk], float)
        qs = {'SC': lambda r: r['SC'], 'SW': lambda r: r['SW'], 'D': lambda r: r['D'], 'INV': lambda r: r['INV'], 'INV_same': lambda r: r['INV_same'],
              'agree_count_identical_invalid': lambda r: reconstruct(r, 'count_identical_invalid'),
              'valid_pair_share': lambda r: 1 - r['INV']}
        o_ = {q: dict(knap=float(arr('knap', f).mean()), s0le=float(arr('s0le', f).mean()),
                      diff_knap_minus_s0le=float((arr('knap', f) - arr('s0le', f)).mean()), ci95=ci(arr('knap', f) - arr('s0le', f), bi)) for q, f in qs.items()}
        # exclude-invalid convention: per item ratio, items with no valid pair in either arm dropped
        ex = {w: arr(w, lambda r: reconstruct(r, 'exclude_invalid')) for w in ARMS}; el = ~np.isnan(ex['knap']) & ~np.isnan(ex['s0le'])
        dx = (ex['knap'] - ex['s0le'])[el]
        o_['agree_exclude_invalid'] = dict(n_items_with_valid_pairs_in_both=int(el.sum()), knap=float(ex['knap'][el].mean()) if el.any() else None,
                                           s0le=float(ex['s0le'][el].mean()) if el.any() else None,
                                           diff_knap_minus_s0le=float(dx.mean()) if el.any() else None,
                                           ci95=ci(dx, rng.integers(0, el.sum(), (NB, el.sum()))) if el.sum() > 1 else None)
        sb[scope] = o_
    sens[b] = sb
res['SUPPLEMENTARY_off_vocab_as_invalid'] = sens
json.dump(res, open(f'{OUT}/decomposition.json', 'w'), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))

# ---------------------------------------------------------------- metrics.json for the engine
# Registered metrics only where estimable. sw_minus_sc_excess_<b> is written only when the prereg's "more stable arm" is
# defined (agreement interval excludes 0); C-0049 intercepts are not estimable (no FP16 arm) and are omitted.
A = res['all']; metrics = {}
for b, tag in (('5.762', '5762'), ('5.155', '5155')):
    v = A[b]['C0050']['primary_excess_SW_minus_SC']
    if v is not None: metrics[f'sw_minus_sc_excess_{tag}'] = {f'more_stable_arm_minus_other_{tag}': [v]}
metrics['abs_demo_generator_delta_5762'] = {'knapsack_minus_s0le_5762': [pos['5.762']['abs_demo_generator_delta']]}
json.dump(metrics, open(f'{OUT}/metrics.json', 'w'), indent=1)

# ---------------------------------------------------------------- figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
x = np.arange(4); C = {'SC': '#2a9d58', 'SW': '#d1495b', 'D': '#8a8f99'}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for i, scope in enumerate(('all', 'cls', 'kv')):
    for o, q in zip((-0.25, 0, 0.25), ('SC', 'SW', 'D')):
        v = [res[scope][b][q]['diff_knap_minus_s0le'] for b in BUD]; c_ = [res[scope][b][q]['ci95'] for b in BUD]
        ax[i].bar(x + o, v, 0.25, color=C[q], label={'SC': 'same-correct pairs', 'SW': 'same-wrong pairs', 'D': 'different-answer pairs'}[q],
                  yerr=np.array([[vv - cc[0] for vv, cc in zip(v, c_)], [cc[1] - vv for vv, cc in zip(v, c_)]]), capsize=2, error_kw=dict(lw=0.8))
    ax[i].axhline(0, color='k', lw=0.6); ax[i].set_xticks(x); ax[i].set_xticklabels(BUD); ax[i].set_xlabel('Memory budget (GiB)')
    ax[i].set_title({'all': 'All 201 items', 'cls': 'cls (demo-order shuffles, 102 items)', 'kv': 'kv (record-order shuffles, 99 items)'}[scope], fontsize=9)
ax[0].set_ylabel('Pair-share difference, knapsack − s0le'); ax[0].legend(fontsize=7)
fig.suptitle('E-0015: decomposition of the E-0012 shuffle-agreement difference (95% item-bootstrap CI, 2000 resamples)', fontsize=9); fig.tight_layout()
fig.savefig(f'{OUT}/figures/component_deltas.png', dpi=100); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
for i, b in enumerate(BUD):
    p = pos[b]; v = np.array(p['quintile_profile_delta_agree']); c_ = np.array(p['quintile_ci95'])
    ax[i].errorbar(np.arange(1, 6), v, yerr=[v - c_[:, 0], c_[:, 1] - v], marker='o', capsize=2, color='#2a6fdb')
    ax[i].axhline(0, color='k', lw=0.6); ax[i].set_xticks(range(1, 6)); ax[i].set_xlabel('Gold-record position quintile (1 = first)')
    me, mc = p['middle_minus_edge'], p['middle_minus_edge_ci95']
    ax[i].set_title(f'{b} GiB\nmiddle−edge {me:+.3f} [{mc[0]:+.3f}, {mc[1]:+.3f}]', fontsize=8)
ax[0].set_ylabel('Agreement difference, knapsack − s0le')
fig.suptitle('EXPLORATORY (positions reconstructed, not saved by E-0012; registered position test not estimated)\n'
             'E-0015: kv (record-order) agreement difference by gold-record position quintile (95% CI, item bootstrap)', fontsize=9); fig.tight_layout()
fig.savefig(f'{OUT}/figures/kv_position_profile.png', dpi=100); plt.close(fig)

# ---------------------------------------------------------------- console summary
for b in BUD:
    a_ = A[b]; c5 = a_['C0050']; p = pos[b]
    print(f"[{b}] dAgree {a_['agree']['diff_knap_minus_s0le']:+.4f} {a_['agree']['ci95']}  dSC {a_['SC']['diff_knap_minus_s0le']:+.4f} dSW {a_['SW']['diff_knap_minus_s0le']:+.4f} "
          f"dD {a_['D']['diff_knap_minus_s0le']:+.4f} | more-stable {c5['more_stable_arm_point']} (defined={c5['more_stable_arm_defined_by_prereg']}) primary exSW-exSC {c5['primary_excess_SW_minus_SC']} "
          f"descriptive knap-s0le (dSW-dSC) {c5['descriptive_knap_minus_s0le_SW_minus_SC']:+.4f} {c5['descriptive_knap_minus_s0le_SW_minus_SC_ci95']} "
          f"| kv {p['delta_agree_document_generator_kv']:+.4f} cls {p['delta_agree_demonstration_generator_cls']:+.4f} contrast {p['generator_contrast_kv_minus_cls']:+.4f} {p['generator_contrast_ci95']} mve {p['middle_minus_edge']:+.4f} {p['middle_minus_edge_ci95']}", flush=True)
print(f'[e0015] parser mismatch flags: {len(audit)}; off-vocab outputs: {res["off_vocab_outputs"]}', flush=True)
print('[e0015] done', flush=True)
