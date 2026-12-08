"""12-01 VERDICT LOGIT PASS (user: judge with all budgets, all tasks, generated tokens AND logits; the stored benchmark outputs carry no logits).
Teacher-forced gold answers on the SAME HELMET-200 items (rebuilt with utils/helmet.py's loader, rows_per_task=200, seed 42; every prompt is
checked against the stored input_sha256 of the s0le run). Real cache path: prefill the prompt into the quantized cache, then feed the gold
answer tokens as one chunk. Per item: gold log-prob (log-sum-exp over the two surface forms 'ans' / ' ans'), per-token gold log-prob, and the
first-token margin (best gold first-token logit minus the best non-gold logit). Diagnosis only (verdict data); never used in search or selection.
    python tests/helmet_logit_probe.py --rows s0le:3,finals:7 --out save/logit/Qwen3-8B_a.jsonl"""
import argparse, csv, hashlib, json, os, random, sys, time
from types import SimpleNamespace
import copy
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tasks', nargs='+', default=['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa', 'icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
import utils.helmet as UH
from transformers import AutoTokenizer
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; L = 16384
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
D_ = {'s0le': f'save/awq_table/2611231600_{m}_{T_}_s0le', 'finals': f'save/awq_table/2611101700_{m}_{T_}_finals'}
fpr = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
def arch_of(t):
    if t == 'fp16': return json.loads(fpr)
    if t.startswith('path='):
        d, i = t[5:].rsplit('#', 1); return json.loads(next(r for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] == i)['arch_json'])
    w, i = t.split(':'); return json.loads(next(r for r in csv.DictReader(open(D_[w] + '/archs.csv')) if r['idx'] == i)['arch_json'])
# ---- rebuild the HELMET-200 items exactly as pred_helmet did (seed 42, rows_per_task 200) and check hashes against the stored s0le run ----
import datasets
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]; ITEMS = {}
ref = {t: {json.loads(x)['i']: json.loads(x)['input_sha256'] for x in open(f'{D_["s0le"]}/m_helmet200_a100/helmet_3_len16384/{t}.jsonl')} for t in a.tasks}
for task in a.tasks:
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', ''); gen = int(c['generation_max_length'])
    args = SimpleNamespace(max_test_samples=200 or n_default, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None; df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    items = data['data']
    if len(items) > 200:
        b = len(items) // 200; sel = [j * b + j % b for j in range(200)]; items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
    rows = []; match = 0
    for i, it in enumerate(items):
        enc = UH._tokenize(it, data, tok, L, gen); h = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest(); match += int(ref[task].get(i) == h)
        ans = it.get('answer', it.get('answers', it.get('label')))
        ans = [str(x) for x in ans] if isinstance(ans, (list, tuple)) else [str(ans)]
        rows.append((i, h, enc.input_ids[0].tolist(), ans[0]))
    print(f'[logit] {task}: {len(rows)} items, hash match with stored s0le run {match}/{len(rows)}; item keys {list(items[0].keys())[:8]}; example gold {rows[0][3]!r}', flush=True)
    assert match >= 0.95 * len(rows), f'{task}: prompts do not reproduce the stored run'
    ITEMS[task] = rows
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=x.shape[1], **kw)
    except TypeError: return mod(x, num_logits_to_keep=x.shape[1], **kw)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'a') as fo, torch.no_grad():
    for tag in a.rows.split(','):
        t0 = time.time(); mod = ev.sample(arch_of(tag))
        for task in a.tasks:
            recs = []
            for i, h, ids, ans in ITEMS[task]:
                forms = [tok(ans, add_special_tokens=False)['input_ids'], tok(' ' + ans, add_special_tokens=False)['input_ids']]
                lps, firsts = [], []
                pre = torch.tensor([ids[:-1]], device='cuda')
                def prefill():
                    try: return mod(pre, use_cache=True, logits_to_keep=1).past_key_values
                    except TypeError: return mod(pre, use_cache=True, num_logits_to_keep=1).past_key_values
                pkv = prefill()
                for fi, g in enumerate(forms):
                    try: pk = copy.deepcopy(pkv) if fi == 0 else pkv
                    except Exception: pk = prefill()
                    x = torch.tensor([[ids[-1]] + g], device='cuda'); lg = fwd(mod, x, past_key_values=pk, use_cache=True).logits[0].float()
                    lp = torch.log_softmax(lg, -1); tl = [float(lp[j, g[j]]) for j in range(len(g))]
                    lps.append(sum(tl)); firsts.append((g[0], lg[0]))
                z = firsts[0][1]; gold_first = {g[0] for g in forms}; best_gold = max(float(z[t]) for t in gold_first)
                zo = z.clone(); zo[list(gold_first)] = -1e9; margin = best_gold - float(zo.max()); top = int(z.argmax())
                recs.append(dict(i=i, h=h, lp=float(np.logaddexp(*lps)), lp_tok=lps, margin=margin, top_is_gold=top in gold_first, n_ans_tok=[len(g) for g in forms]))
                del pkv
            row = dict(tag=tag, task=task, recs=recs, lp=float(np.mean([r['lp'] for r in recs])), margin=float(np.mean([r['margin'] for r in recs])), top1=float(np.mean([r['top_is_gold'] for r in recs])))
            fo.write(json.dumps(row) + '\n'); fo.flush()
            print(f'[logit] {tag} {task}: mean gold lp {row["lp"]:.3f} margin {row["margin"]:+.3f} top1 {row["top1"]:.3f} ({time.time() - t0:.0f} s)', flush=True)
print('[logit] done', flush=True)
