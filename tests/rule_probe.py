"""12-01 RULE-INDUCTION ORACLE PROBE (Codex R3 B1 with Claude's three changes; registration agreed in twin/codex/R3_review_codex.md, PROJECT.md 12-01).
Benchmark-free calibration object with an EXECUTABLE ORACLE (never FP16 matching):
  symbolic: latent Boolean program over 8 binary attributes (literals with optional negation, <= 2 AND/OR ops; deduplicated truth tables,
            constants excluded; uniform prior); 112 distinct demonstrations, 8 UNSEEN queries; exact posterior p*(y|D,x) by enumeration.
  semantic: 4 of 20 frozen lexicon categories (tests/rule_lexicon.py), random label ids per episode; 28 demonstrations per category, 2 UNSEEN
            items per category as queries; p* = one-hot on the episode label of the query's category.
Context: fixed gov_report distractor text (explicitly separated) + the task block, total 16384 (primary) or 4096 (secondary) tokens; the same
informative examples / order / queries at both lengths. Each query is its own forward (no earlier answers leak into later queries).
Per query, at the answer position: logits over the valid label set A -> q^A; S = [CE(p*, q^A) - H(p*)] / log|A| (normalised oracle excess log
loss); decoded answer = argmax over the FULL vocabulary (invalid -> p* = 0) -> Bayes regret max p* - p*(a). Controls: FP16 with shuffled labels.
    python tests/rule_probe.py --out save/rule/Qwen3-8B.jsonl"""
import argparse, csv, hashlib, itertools, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--seeds', type=int, nargs='+', default=[1000, 1001]); ap.add_argument('--n_ep', type=int, default=16)
ap.add_argument('--lengths', type=int, nargs='+', default=[16384, 4096]); ap.add_argument('--rows', default='fp16,fp16_shuf,s0le:3,icswap:1,s0le:6,icswap:5'); ap.add_argument('--gens', nargs='+', default=['symbolic', 'semantic']); ap.add_argument('--sem_seeds', type=int, nargs='+', default=None)
ap.add_argument('--rows_file', default=None, help='json list of [dir, idx, name]; rows become path=<dir>#<idx>'); a = ap.parse_args()
if a.rows_file: a.rows = ','.join(f'path={d}#{i}' for d, i, _ in json.load(open(a.rows_file)))
from tests.rule_lexicon import CATS
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
LEX_SHA = hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_lexicon.py'), 'rb').read()).hexdigest()[:16]
SRC_SHA = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); E = lambda s: tok(s, add_special_tokens=False)['input_ids']
DIG = [E(str(d)) for d in range(10)]; assert all(len(x) == 1 for x in DIG); DIG = [x[0] for x in DIG]
# ---------------- symbolic hypothesis class: truth tables over 8 binary attributes ----------------
X = np.array(list(itertools.product([0, 1], repeat=8)), dtype=bool)            # 256 x 8
LIT = [X[:, i] if not n else ~X[:, i] for i in range(8) for n in (0, 1)]
OPS = (np.logical_and, np.logical_or); tabs = {}
for l1 in LIT: tabs[l1.tobytes()] = l1
for l1, l2 in itertools.product(LIT, LIT):
    for op in OPS: t = op(l1, l2); tabs[t.tobytes()] = t
for l1, l2, l3 in itertools.product(LIT, LIT, LIT):
    for o1, o2 in itertools.product(OPS, OPS): t = o2(o1(l1, l2), l3); tabs[t.tobytes()] = t
TAB = np.array([t for t in tabs.values() if 0 < t.sum() < 256])                # unique non-constant tables
print(f'[rule] symbolic class: {len(TAB)} unique non-constant truth tables; lexicon sha {LEX_SHA}; source sha {SRC_SHA}', flush=True)
render_x = lambda x: ' '.join((c.upper() if v else c.lower()) for c, v in zip('ABCDEFGH', x))
def ep_symbolic(r):
    t = TAB[r.integers(len(TAB))]; perm = r.permutation(256); demo, qry = perm[:112], perm[112:120]
    C = TAB[(TAB[:, demo] == t[demo]).all(1)]                                   # posterior support (uniform prior)
    p1 = C[:, qry].mean(0)
    D = [(render_x(X[i]), int(t[i])) for i in demo]; Q = [(render_x(X[i]), np.array([1 - p1[j], p1[j]])) for j, i in enumerate(qry)]
    return D, Q, [0, 1]
def ep_semantic(r):
    cats = r.choice(sorted(CATS), 4, replace=False); lab = r.permutation(4); D, Q = [], []
    for c, l in zip(cats, lab):
        items = list(r.permutation(CATS[c])); Q += [(w, np.eye(4)[l]) for w in items[:2]]; D += [(w, int(l)) for w in items[2:]]
    D = [D[i] for i in r.permutation(len(D))]; Q = [Q[i] for i in r.permutation(len(Q))]
    return D, Q, [0, 1, 2, 3]
GEN = {'symbolic': ep_symbolic, 'semantic': ep_semantic}
DOCS = []
for inp_, am_, _ in ev.train_loaders['chat:gov_report']:
    for i_ in range(inp_.shape[0]): DOCS.append(inp_[i_].tolist())
DIS = [t for d in DOCS for t in d[64:-64]]                                      # fixed distractor stream (gov_report, template ends dropped)
HEAD = E('The following text is unrelated background material.\n\n'); SEP = E('\n\n=== Task: each input has a label given by a hidden rule. Infer the rule from the examples and label the last input. ===\n\n')
def build(D, Q, labels, L, shuffle_rng=None):
    ys = [y for _, y in D]
    if shuffle_rng is not None: ys = list(shuffle_rng.permutation(ys))
    demo = []
    for (x, _), y in zip(D, ys): demo += E(f'Input: {x}\nLabel: ') + [DIG[labels[y]]] + E('\n\n')
    qs = [E(f'Input: {x}\nLabel: ') for x, _ in Q]; room = L - len(HEAD) - len(SEP) - len(demo) - max(len(q) for q in qs) - 1
    assert room > 0, (L, len(demo)); pre = HEAD + DIS[:room] + SEP + demo
    return [pre + q for q in qs]
SEEDS = {g: (a.sem_seeds if (g == 'semantic' and a.sem_seeds) else a.seeds) for g in GEN}
EPS = {(g, sd): [GEN[g](np.random.default_rng(sd * 100 + e + (0 if g == 'symbolic' else 50))) for e in range(a.n_ep)] for g in GEN for sd in SEEDS[g]}
src = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv'))); sw = list(csv.DictReader(open(f'save/awq_table/2612011430_{m}_{T_}_icswap/archs.csv'))); fin = list(csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T_}_finals/archs.csv')))
fpr = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
def arch_of(tag):
    if tag.startswith('fp16'): return json.loads(fpr)
    if tag.startswith('path='):
        d, i = tag[5:].rsplit('#', 1); return json.loads(next(r for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] == i)['arch_json'])
    w, b = tag.split(':'); return json.loads({'s0le': src, 'icswap': sw, 'finals': fin}[w][int(b)]['arch_json'])
os.makedirs(os.path.dirname(a.out), exist_ok=True)
done = {(x['tag'], x['gen'], x['L'], x['seed']) for x in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
with open(a.out, 'a') as fo, torch.no_grad():
    for tag in a.rows.split(','):
        t0 = time.time(); mod = ev.sample(arch_of(tag)); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False
        for g in a.gens:
            for L in a.lengths:
                for sd in SEEDS[g]:
                    if (tag, g, L, sd) in done: continue
                    recs = []
                    for e, (D, Q, labels) in enumerate(EPS[(g, sd)]):
                        labmap = labels                                           # label index -> digit token
                        seqs = build(D, Q, labmap, L, np.random.default_rng(10_000 + sd * 100 + e) if tag == 'fp16_shuf' else None)
                        A = [DIG[l] for l in labmap]
                        for qi, (ids, (_, ps)) in enumerate(zip(seqs, Q)):
                            x = torch.tensor([ids], device='cuda')
                            try: z = mod(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                            except TypeError: z = mod(x, use_cache=False, num_logits_to_keep=1).logits[0, -1].float()
                            la = torch.log_softmax(z[A], 0).cpu().numpy(); pz = np.asarray(ps, float); H = -sum(p * np.log(p) for p in pz if p > 0)
                            S = float((-(pz * la).sum() - H) / np.log(len(A))); top = int(z.argmax()); valid = top in A
                            pa = float(pz[A.index(top)]) if valid else 0.0; mass = float(torch.softmax(z, 0)[A].sum())
                            maj = int(np.bincount([y for _, y in D], minlength=len(A)).argmax())   # context-free baseline: majority demo label
                            recs.append(dict(ep=e, q=qi, maj_acc=float(pz[maj]), S=S, regret=float(pz.max() - pa), acc_oracle=pa, valid=valid, mass=mass, ntok=len(ids)))
                    row = dict(tag=tag, gen=g, L=L, seed=sd, lex=LEX_SHA, src=SRC_SHA, recs=recs, S=float(np.mean([r['S'] for r in recs])), regret=float(np.mean([r['regret'] for r in recs])),
                               acc=float(np.mean([r['acc_oracle'] for r in recs])), valid=float(np.mean([r['valid'] for r in recs])), mass=float(np.mean([r['mass'] for r in recs])))
                    fo.write(json.dumps(row) + '\n'); fo.flush()
                    print(f'[rule] {tag} {g} L{L} s{sd}: S {row["S"]:.4f} regret {row["regret"]:.4f} acc {row["acc"]:.3f} valid {row["valid"]:.3f} mass {row["mass"]:.3f} ({time.time() - t0:.0f} s)', flush=True)
print('[rule] done', flush=True)
