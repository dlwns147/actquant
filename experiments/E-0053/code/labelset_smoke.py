"""E-0053 item (3)+(4) smoke: full label-set log-probs on the 16K HELMET ICL path (tf5 stack, real KIVI cache path),
for the real prompt and a content-free prompt built from the SAME training-split demonstrations (question text -> "N/A").
Arms: fp16 (axis_impact row 0), finals:13 (knapsack 5.762), s0le:6 (5.762). Items: <= 20 per arm (3 per ICL task,
the first discordant knap13-vs-fp16 / knap13-vs-s0le6 items at 5.762 in index order, from results/discordant_items.jsonl).
Label score of label c (string of digits): one prefill of the prompt minus its last token, then teacher forcing of
[last, ' '+c tokens], log P(tokens) + log P(newline stop) (= E-0002 / R17 cand_lp convention, extended to ALL labels);
recorded: sum, n_tok (label tokens + 1 stop), mean = sum / n_tok (length-normalised, arXiv:2511.14385).
Run from the tf5 tree (cwd /SSD/actquant_rloop/work/search_tf5):
    python3 -u <this> --arm finals:13 --out <results/smoke>/lp_<arm>.jsonl [--n_per_task 3]"""
import argparse, copy, csv, hashlib, json, os, random, re, sys, time
from types import SimpleNamespace
os.environ.setdefault('USE_HUB_KERNELS', '0')
import numpy as np, torch
sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n_per_task', type=int, default=3)
ap.add_argument('--tasks', nargs='+', default=['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150'])
a = ap.parse_args()
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0053'; D = '/SSD/actquant_rloop/E-0053'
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
ARCH = {'fp16': (f'{D}/archs/axis_impact_archs.csv', '0'), 'finals:13': ('save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv', '13'),
        's0le:6': (f'{D}/archs/s0le_archs.csv', '6')}
f_, i_ = ARCH[a.arm]; arch = json.loads(next(r for r in csv.DictReader(open(f_)) if r['idx'] == i_)['arch_json'])
mod = ev.sample(arch); mod.eval(); t_load = time.time() - t0
print(f'[smoke] {a.arm} loaded in {t_load:.0f} s; training={mod.training}', flush=True)
# ---- item selection (verdict items only as labelled diagnosis; no selection / calibration use)
sel = {}
for l in open(f'{E}/results/discordant_items.jsonl'):
    r = json.loads(l)
    if r['budget'] == '5.762' and r['pair'] in ('knap-fp16', 'knap-s0le') and r['h'] not in sel.get(r['task'], []):
        sel.setdefault(r['task'], []).append(r['h'])
ref = {t: {json.loads(x)['i']: json.loads(x)['input_sha256'] for x in open(f'{D}/a100/s0le_3/{t}.jsonl')} for t in a.tasks}
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]
LAB = re.compile(r'(label: )(\d+)(?=\n|$)')
NL = list({tok.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tok.unk_token_id})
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
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'w') as fo, torch.no_grad():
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
        want = sel.get(task, [])[:a.n_per_task]; got = 0
        for i, it in enumerate(items):
            if got >= len(want): break
            enc = UH._tokenize(it, data, tok, L, gen); h = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()
            if h not in want: continue
            got += 1; it = dict(it)
            labels = sorted({m_.group(2) for m_ in LAB.finditer(it['context'])}, key=int)
            # content-free prompt: same demonstrations (training split), question text replaced by "N/A"
            it_cf = dict(it); it_cf['question'] = 'N/A'
            enc_cf = UH._tokenize(it_cf, data, tok, L, gen)
            q_in_ctx = it['question'].strip() in it['context']
            lp, tp, tc = labelset_lp(enc.input_ids[0].tolist(), labels)
            lp_cf, tp2, tc2 = labelset_lp(enc_cf.input_ids[0].tolist(), labels)
            am_sum = max(lp, key=lambda k: lp[k][0]); am_mean = max(lp, key=lambda k: lp[k][0] / lp[k][1])
            rec = dict(arm=a.arm, task=task, i=i, h=h, hash_match_stored=(ref[task].get(i) == h), gold=str(it['answer']), n_labels=len(labels),
                       gold_in_labelset=str(it['answer']) in labels, question_in_demos=q_in_ctx, n_ctx_tok=int(enc.input_ids.shape[1]), n_cf_tok=int(enc_cf.input_ids.shape[1]),
                       argmax_sum=am_sum, argmax_mean=am_mean, argmax_cf_sum=max(lp_cf, key=lambda k: lp_cf[k][0]),
                       t_prefill=round(tp, 2), t_labels=round(tc, 2), t_prefill_cf=round(tp2, 2), t_labels_cf=round(tc2, 2), lp=lp, lp_cf=lp_cf)
            fo.write(json.dumps(rec) + '\n'); fo.flush()
            print(f'[smoke] {a.arm} {task} i={i} hash_ok={rec["hash_match_stored"]} gold={rec["gold"]} argmax={am_sum}/{am_mean} cf_argmax={rec["argmax_cf_sum"]} '
                  f'labels={len(labels)} t={tp:.1f}+{tc:.1f}s cf {tp2:.1f}+{tc2:.1f}s', flush=True)
print(f'[smoke] done {a.arm} total {time.time() - t0:.0f} s; peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
