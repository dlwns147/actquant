"""E-0055 scoring job (one arm per process; extends E-0053 code/labelset_smoke.py, same 16K HELMET ICL path, tf5 stack,
real KIVI cache path, sdpa). For every UNIQUE question (prompt sha256) of the 4 HELMET-200 ICL tasks:
  - full label-set scores for the REAL prompt and the CONTENT-FREE prompt (same demos + label mapping, question "N/A"):
    score(label) = log P(' ' + label tokens) + log P(newline stop)   (E-0053 smoke path: one prefill of the prompt minus its
    last token, deep-copied cache per label, teacher forcing of [last, ' '+label tokens]); the label set is the item's
    full label set = str(0..num_labels-1) (HELMET maps classes to a per-item permutation of these integers);
  - production prediction: greedy generation (HELMET pred_helmet settings: max_new_tokens = generation_max_length,
    stop = eos + newline), parsed by HELMET's ICL post_process; emitted token ids, length, first-step top-5 log-probs.
Writes one JSON line per unique item to --out (resumable: items already in --out are skipped).
Run from the tf5 tree (cwd /SSD/actquant_rloop/work/search_tf5):
    python3 -u <this> --arm knapsack --out <dir>/knapsack.jsonl [--first_n 5] [--e53_items] [--tasks ...]"""
import argparse, copy, csv, hashlib, json, os, random, re, sys, time
from types import SimpleNamespace
os.environ.setdefault('USE_HUB_KERNELS', '0')
import numpy as np, torch
sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=['fp16', 'knapsack', 's0le'])
ap.add_argument('--out', required=True)
ap.add_argument('--first_n', type=int, default=0, help='smoke: only the first N unique items per task (0 = all)')
ap.add_argument('--e53_items', action='store_true', help='smoke: also the 12 E-0053 smoke items (sanity a)')
ap.add_argument('--tasks', nargs='+', default=['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150'])
a = ap.parse_args()
E53 = '/SSD/actquant_rloop/work/rloop/experiments/E-0053'; D = '/SSD/actquant_rloop/E-0053'
NUM = {'icl_trec_coarse': 6, 'icl_trec_fine': 50, 'icl_banking77': 77, 'icl_clinic150': 151}
import utils.helmet as UH
UH.HELMET_DIR = f'{D}/HELMET'
import evaluator as EV
_init = EV.LlamaEvaluator.__init__
def _init_noloaders(self, *x, **kw):
    kw.update(datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={}); return _init(self, *x, **kw)
EV.LlamaEvaluator.__init__ = _init_noloaders
from accelerate import Accelerator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from transformers import AutoTokenizer
import datasets
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; L = 16384
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
t0 = time.time()
ev = EV.LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                       datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                       group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                       k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
ARCH = {'fp16': (f'{D}/archs/axis_impact_archs.csv', '0'),
        'knapsack': ('save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv', '13'),
        's0le': (f'{D}/archs/s0le_archs.csv', '6')}
f_, i_ = ARCH[a.arm]; arch = json.loads(next(r for r in csv.DictReader(open(f_)) if r['idx'] == i_)['arch_json'])
mod = ev.sample(arch); mod.eval(); t_load = time.time() - t0
print(f'[e55] {a.arm} loaded in {t_load:.0f} s; training={mod.training}', flush=True)
e53 = {}
if a.e53_items:
    for l in open(f'{E53}/results/smoke/lp_fp16.jsonl'):
        r = json.loads(l); e53.setdefault(r['task'], set()).add(r['h'])
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]
LAB = re.compile(r'(label: )(\d+)(?=\n|$)')
NL = list({tok.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tok.unk_token_id})
EOS = mod.generation_config.eos_token_id; EOS = list(EOS) if isinstance(EOS, (list, tuple)) else [EOS]
def fwd(x, **kw):
    try: return mod(x, logits_to_keep=x.shape[1], **kw)
    except TypeError: return mod(x, num_logits_to_keep=x.shape[1], **kw)
@torch.no_grad()
def labelset_lp(ids, labels):
    x = torch.tensor([ids], device='cuda'); torch.cuda.synchronize(); t = time.time()
    pkv0 = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values; torch.cuda.synchronize(); t_pre = time.time() - t
    out = {}; t = time.time()
    for c in labels:
        g = tok(' ' + c, add_special_tokens=False)['input_ids']
        pk = copy.deepcopy(pkv0); y = torch.tensor([[ids[-1]] + g], device='cuda'); lg = fwd(y, past_key_values=pk, use_cache=True).logits[0].float()
        lp = torch.log_softmax(lg, -1); s = sum(float(lp[j, g[j]]) for j in range(len(g))) + float(torch.logsumexp(lp[len(g), NL], 0))
        out[c] = [round(s, 5), len(g) + 1]; del pk
    torch.cuda.synchronize(); t_c = time.time() - t; del pkv0; torch.cuda.empty_cache()
    return out, t_pre, t_c
@torch.no_grad()
def generate(enc, gen):
    enc = enc.to('cuda'); n_in = enc.input_ids.size(1); t = time.time()
    o = mod.generate(**enc, max_new_tokens=gen, do_sample=False, num_beams=1, temperature=1.0, eos_token_id=EOS + NL,
                     pad_token_id=tok.pad_token_id or EOS[0], return_dict_in_generate=True, output_scores=True)
    ids = o.sequences[0, n_in:].tolist(); lp0 = torch.log_softmax(o.scores[0][0].float(), -1); v, ix = lp0.topk(5)
    top5 = [[tok.decode([int(j)]), round(float(x), 5)] for x, j in zip(v, ix)]
    return ids, top5, time.time() - t
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)['h'] for l in open(a.out) if l.strip()}
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
n_new = 0
with open(a.out, 'a') as fo, torch.no_grad():
    for task in a.tasks:
        cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', ''); gen = int(c['generation_max_length'])
        args = SimpleNamespace(max_test_samples=200, shots=shots, seed=42)
        tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None; df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
        random.seed(42); _map = datasets.Dataset.map
        datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
        try: data = hdata.load_data(args, name, tf, df)
        finally: datasets.Dataset.map = _map
        items = data['data']
        if len(items) > 200:
            b = len(items) // 200; s_ = [j * b + j % b for j in range(200)]; items = items.select(s_) if hasattr(items, 'select') else [items[j] for j in s_]
        seen = set(); n_first = 0
        for i, it in enumerate(items):
            enc = UH._tokenize(it, data, tok, L, gen); h = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()
            if h in seen: continue
            seen.add(h)
            want = (a.first_n == 0) or (n_first < a.first_n) or (h in e53.get(task, ()))
            if n_first < a.first_n: n_first += 1
            if not want or h in done: continue
            it = dict(it); n = NUM[task]; labels = [str(k) for k in range(n)]
            ctx_labels = sorted({m_.group(2) for m_ in LAB.finditer(it['context'])}, key=int)
            ls = (int(hashlib.sha256(it['question'].encode('utf-8')).hexdigest(), 16) + 42) % 2**31
            perm = list(range(n)); random.seed(ls); random.shuffle(perm)          # perm[class] = label int (HELMET load_icl)
            inv = {str(v): k for k, v in enumerate(perm)}
            it_cf = dict(it); it_cf['question'] = 'N/A'
            enc_cf = UH._tokenize(it_cf, data, tok, L, gen)
            h_cf = hashlib.sha256(enc_cf.input_ids.cpu().numpy().tobytes()).hexdigest()
            lp, tp, tc = labelset_lp(enc.input_ids[0].tolist(), labels)
            lp_cf, tp2, tc2 = labelset_lp(enc_cf.input_ids[0].tolist(), labels)
            gids, top5, tg = generate(enc, gen)
            text = tok.decode(gids, skip_special_tokens=True)
            o = {'output': data['system_template'].format(**it) + text, 'input_len': int(enc.input_ids.size(1)), 'output_len': len(gids)}
            mets, others = data['post_process'](o, it)
            am = max(labels, key=lambda k: lp[k][0])
            rec = dict(arm=a.arm, task=task, i=i, h=h, h_cf=h_cf, gold=str(it['answer']), gold_class=inv[str(it['answer'])], perm=perm,
                       n_labels=n, ctx_labels_full=(ctx_labels == labels), question_in_demos=it['question'].strip() in it['context'],
                       n_ctx_tok=int(enc.input_ids.shape[1]), n_cf_tok=int(enc_cf.input_ids.shape[1]),
                       argmax_sum=am, correct_constrained=int(am == str(it['answer'])),
                       gen_ids=gids, gen_text=text, gen_len=len(gids), gen_top5_first=top5, parsed=others.get('parsed_output'),
                       parsed_class=inv.get(str(others.get('parsed_output')).strip()), correct_production=float(mets[metric]),
                       t_prefill=round(tp, 2), t_labels=round(tc, 2), t_prefill_cf=round(tp2, 2), t_labels_cf=round(tc2, 2), t_gen=round(tg, 2),
                       lp={k: v[0] for k, v in lp.items()}, lp_cf={k: v[0] for k, v in lp_cf.items()}, ntok={k: v[1] for k, v in lp.items()})
            fo.write(json.dumps(rec) + '\n'); fo.flush(); n_new += 1
            print(f'[e55] {a.arm} {task} i={i} gold={rec["gold"]} argmax={am} gen={text!r} parsed={rec["parsed"]} '
                  f't={tp:.1f}+{tc:.1f}s cf {tp2:.1f}+{tc2:.1f}s gen {tg:.1f}s', flush=True)
print(f'[e55] done {a.arm}: {n_new} new items, total {time.time() - t0:.0f} s; peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
