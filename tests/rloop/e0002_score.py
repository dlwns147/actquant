"""E-0002 (rloop, thread T01) six-label score recovery for archived R17 TREC-coarse prompts. New file; tests/rename_probe.py is untouched.
Setup copied verbatim from tests/rename_probe.py (same evaluator, arms, prompt rebuild, hash check, maps, cand_lp on the real cache path).
For every distinct prompt and each of the 4 maps (identity + 3 R17 renamings): terminated log-prob log P(' c' + newline-stop) of ALL six class
names. No generation (greedy outputs are reused from save/rename/*.jsonl, same L40S hardware). Repeat noise: for the first --n_rep prompts in
sha256-hash order, the identity-map scores are recomputed a second time in the same job (fresh prefill) and stored as rep.
    python tests/rloop/e0002_score.py --rows fp16 --out save/rloop_e0002/fp16.jsonl [--limit 1]"""
import argparse, csv, hashlib, json, os, random, sys, time
from types import SimpleNamespace
import copy
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tasks', nargs='+', default=['icl_trec_coarse']); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--n_rep', type=int, default=24); a = ap.parse_args()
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
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]; ITEMS = {}; DATA = {}; GEN = {}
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
        rows.append((i, h, enc.input_ids[0].tolist(), ans[0], dict(it)))
    print(f'[logit] {task}: {len(rows)} items, hash match with stored s0le run {match}/{len(rows)}; item keys {list(items[0].keys())[:8]}; example gold {rows[0][3]!r}', flush=True)
    assert match >= 0.95 * len(rows), f'{task}: prompts do not reproduce the stored run'
    ITEMS[task] = rows; DATA[task] = data; GEN[task] = gen

import re
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=x.shape[1], **kw)
    except TypeError: return mod(x, num_logits_to_keep=x.shape[1], **kw)
NL = list({tok.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tok.unk_token_id})
LAB = re.compile(r'(label: )(\d+)(?=\n|$)')
def maps_for(ids, i):
    groups = {}
    for x in sorted(set(ids), key=int): groups.setdefault(len(x), []).append(x)
    out = [{x: x for x in ids}]
    for k in range(1, 4):
        m = {}
        for g in groups.values():
            n = len(g)
            if n < 2: m.update({x: x for x in g}); continue
            step = max(1, (n - 1) // 3); sh = 1 + ((k - 1) * step + i) % (n - 1)
            m.update({g[j]: g[(j + sh) % n] for j in range(n)})
        out.append(m)
    return out
@torch.no_grad()
def cand_lp(mod, pkv0, last_id, cands):
    out = {}
    for c in cands:
        g = tok(' ' + c, add_special_tokens=False)['input_ids']
        pk = copy.deepcopy(pkv0); x = torch.tensor([[last_id] + g], device='cuda'); lg = fwd(mod, x, past_key_values=pk, use_cache=True).logits[0].float()
        lp = torch.log_softmax(lg, -1); s_ = sum(float(lp[j, g[j]]) for j in range(len(g))); s_ += float(torch.logsumexp(lp[len(g), NL], 0)); out[c] = s_
        del pk
    return out
@torch.no_grad()
def score(mod, enc, cands):
    pre = enc.input_ids[:, :-1]; pkv0 = mod(pre, use_cache=True, logits_to_keep=1).past_key_values
    r = cand_lp(mod, pkv0, int(enc.input_ids[0, -1]), cands); del pkv0; torch.cuda.empty_cache(); return r
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, 'w') as fo, torch.no_grad():
    for tag in a.rows.split(','):
        mod = ev.sample(arch_of(tag))
        for task in a.tasks:
            data = DATA[task]; gen = GEN[task]; seen = set(); todo = []
            for i, h, ids, ans, it in ITEMS[task]:
                if h in seen: continue
                seen.add(h); todo.append((i, h, it))
            REP = set(sorted(h for _, h, _ in todo)[:a.n_rep])
            if a.limit: todo = todo[:a.limit]; REP = {todo[0][1]}
            t0 = time.time()
            for n_, (i, h, it) in enumerate(todo):
                labs = [m_.group(2) for m_ in LAB.finditer(it['context'])] + [str(it['answer'])]
                CL = sorted(set(labs), key=int); MP = maps_for(labs, i); rec = dict(tag=tag, task=task, i=i, h=h, gold=str(it['answer']), classes=CL, maps=[])
                for k, mp in enumerate(MP):
                    it2 = dict(it); it2['context'] = LAB.sub(lambda m_: m_.group(1) + mp[m_.group(2)], it['context']); it2['answer'] = mp[str(it['answer'])]
                    enc = UH._tokenize(it2, data, tok, L, gen).to('cuda')
                    if k == 0: assert hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest() == h, 'identity map does not reproduce the stored prompt'
                    ph = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()
                    d = dict(k=k, map=mp, gold=it2['answer'], prompt_sha256=ph, lp=score(mod, enc, CL))
                    if k == 0 and h in REP: d['rep'] = score(mod, enc, CL)
                    rec['maps'].append(d)
                fo.write(json.dumps(rec) + '\n'); fo.flush()
                if n_ < 3 or n_ % 25 == 0: print(f'[e0002] {tag} {task} {n_ + 1}/{len(todo)} {time.time() - t0:.0f} s; lp0 {rec["maps"][0]["lp"]}', flush=True)
            print(f'[e0002] {tag} {task}: {len(todo)} prompts in {time.time() - t0:.0f} s', flush=True)
        del mod; torch.cuda.empty_cache()
print('[e0002] done', flush=True)
