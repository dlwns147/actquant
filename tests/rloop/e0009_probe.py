"""E-0009 GPU probe: semantic label-binding episodes (generator of tests/rule_probe.py, verbatim) at 16384 tokens, greedy
decoding of a complete answer for every query, for configurations from the sealed manifest (or FP16).
Per query: first greedy token over the full vocabulary; if it is a label digit, a second forward with it appended gives
the next greedy token, which must be a stop (newline-only token or end-of-sequence). Event types: correct,
wrong_label (recognised label, not gold), invalid (first token is not a label), extra_token (label followed by a non-stop
token, i.e. the answer is not complete within 2 tokens). Also stores gold-label log-probability (full-vocabulary
log-softmax; labels are single tokens so the summed conditional log-probability is this one term), all label
log-probabilities and the gold-minus-strongest-competing-label margin.
    python3 -u tests/rloop/e0009_probe.py --manifest M --split disc --names a,b --out f.jsonl [--quiet] [--n_ep 1] [--repeat 2]"""
import argparse, hashlib, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--split', required=True, choices=['disc', 'hold'])
ap.add_argument('--names', required=True); ap.add_argument('--out', required=True); ap.add_argument('--quiet', action='store_true', help='do not print accuracy (sealed split)')
ap.add_argument('--n_ep', type=int, default=None); ap.add_argument('--repeat', type=int, default=1); a = ap.parse_args()
MAN = json.load(open(a.manifest)); MSHA = hashlib.sha256(open(a.manifest, 'rb').read()).hexdigest()
from tests.rule_lexicon import CATS
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
import csv
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; L_ = 16384
SRC_SHA = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
t_load0 = time.time()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
t_load_ev = time.time() - t_load0
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); E = lambda s: tok(s, add_special_tokens=False)['input_ids']
DIG = [E(str(d)) for d in range(10)]; assert all(len(x) == 1 for x in DIG); DIG = [x[0] for x in DIG]
STOP = {i for i in range(len(tok)) if (lambda s: s.strip() == '' and '\n' in s)(tok.decode([i]))}
for sp_ in ('eos_token_id', 'pad_token_id'):
    v = getattr(tok, sp_, None)
    if v is not None: STOP.add(v)
for s_ in ('<|im_end|>', '<|endoftext|>'):
    i_ = tok.convert_tokens_to_ids(s_)
    if isinstance(i_, int) and i_ >= 0: STOP.add(i_)
def ep_semantic(r):                                                   # verbatim from tests/rule_probe.py
    cats = r.choice(sorted(CATS), 4, replace=False); lab = r.permutation(4); D, Q = [], []
    for c, l in zip(cats, lab):
        items = list(r.permutation(CATS[c])); Q += [(w, np.eye(4)[l]) for w in items[:2]]; D += [(w, int(l)) for w in items[2:]]
    D = [D[i] for i in r.permutation(len(D))]; Q = [Q[i] for i in r.permutation(len(Q))]
    return D, Q, [0, 1, 2, 3]
DOCS = []
for inp_, am_, _ in ev.train_loaders['chat:gov_report']:
    for i_ in range(inp_.shape[0]): DOCS.append(inp_[i_].tolist())
DIS = [t for d in DOCS for t in d[64:-64]]
HEAD = E('The following text is unrelated background material.\n\n'); SEP = E('\n\n=== Task: each input has a label given by a hidden rule. Infer the rule from the examples and label the last input. ===\n\n')
def build(D, Q, labels, L):                                          # verbatim from tests/rule_probe.py (no shuffle)
    demo = []
    for x, y in D: demo += E(f'Input: {x}\nLabel: ') + [DIG[labels[y]]] + E('\n\n')
    qs = [E(f'Input: {x}\nLabel: ') for x, _ in Q]; room = L - len(HEAD) - len(SEP) - len(demo) - max(len(q) for q in qs) - 1
    assert room > 0, (L, len(demo)); pre = HEAD + DIS[:room] + SEP + demo
    return [pre + q for q in qs]
EP = MAN['episodes'][a.split]; n_ep = a.n_ep or EP['n_ep']
EPS = [ep_semantic(np.random.default_rng(EP['seed'] * 100 + e + 50)) for e in range(n_ep)]
fpr = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
CF = {c['name']: c for c in MAN['configs']}
def last_logits(mod, ids):
    x = torch.tensor([ids], device='cuda')
    try: return mod(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    except TypeError: return mod(x, use_cache=False, num_logits_to_keep=1).logits[0, -1].float()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
done = {(x['name'], x['rep']) for x in map(json.loads, open(a.out)) if x.get('src') == SRC_SHA and x['split'] == a.split and x['n_ep'] == n_ep and x['manifest_sha'] == MSHA} if os.path.exists(a.out) else set()   # resume only rows of this scorer / split / episode count / manifest
with open(a.out, 'a') as fo, torch.no_grad():
    for name in a.names.split(','):
        if all((name, rp) in done for rp in range(a.repeat)): continue
        t0 = time.time(); arch = json.loads(fpr) if name == 'fp16' else CF[name]['arch']
        if name != 'fp16': assert CF[name]['split'] == a.split, (name, a.split)
        mod = ev.sample(arch); mod.eval(); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False
        t_load = time.time() - t0
        for rp in range(a.repeat):
            if (name, rp) in done: continue
            t1 = time.time(); recs = []
            for e, (D, Q, labels) in enumerate(EPS):
                A = [DIG[l] for l in labels]; seqs = build(D, Q, labels, L_)
                for qi, (ids, (_, ps)) in enumerate(zip(seqs, Q)):
                    gold = int(np.argmax(ps)); z = last_logits(mod, ids); lp = torch.log_softmax(z, 0)
                    lab_lp = [float(lp[t]) for t in A]; t1_ = int(z.argmax()); t2_ = None
                    if t1_ in A:
                        t2_ = int(last_logits(mod, ids + [t1_]).argmax())
                        ev_ = ('correct' if A.index(t1_) == gold else 'wrong_label') if t2_ in STOP else 'extra_token'
                    else: ev_ = 'invalid'
                    recs.append(dict(ep=e, q=qi, gold=gold, event=ev_, wrong=int(ev_ != 'correct'), tok1=t1_, tok2=t2_, gold_lp=lab_lp[gold], label_lp=lab_lp,
                                     margin=lab_lp[gold] - max(v for k_, v in enumerate(lab_lp) if k_ != gold), ntok=len(ids)))
            row = dict(name=name, rep=rp, split=a.split, manifest_sha=MSHA, src=SRC_SHA, n_ep=n_ep, load_s=t_load, ev_init_s=t_load_ev, infer_s=time.time() - t1,
                       mem_gib=(CF[name]['mem_gib'] if name != 'fp16' else None), recs=recs)
            fo.write(json.dumps(row) + '\n'); fo.flush()
            msg = f'[e0009] {name} {a.split} rep{rp}: {len(recs)} queries, load {t_load:.0f} s, infer {time.time() - t1:.0f} s'
            if not a.quiet: msg += f', wrong {np.mean([r["wrong"] for r in recs]):.3f}, events {dict(zip(*np.unique([r["event"] for r in recs], return_counts=True)))}'
            print(msg, flush=True)
        del mod; torch.cuda.empty_cache()
print('[e0009] done', flush=True)
