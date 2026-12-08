"""12-02 R17 ANSWER-NAME PREFERENCE MECHANISM TEST (Codex R16 H1; design reviewed in twin/codex/R17_review_by_codex.md). HELMET-200 ICL items at
16K, distinct prompts per task. Identity + 3 fixed-point-free label renamings within digit-length groups, counterbalanced by an item-dependent
rotation, applied to the demo labels and the gold. Greedy generation (the verdict's stop rule) under every map; for prompts where this arm or
a stored target-budget arm erred under the identity, the terminated log-prob of each old wrong name and its mapped name (real cache path).
Primary statistic (offline): per prompt, the original wrong string persisting (+1) vs the original wrong class persisting under its new name (-1).
Diagnosis on verdict items only; never a metric or a selection input.
    python tests/rename_probe.py --rows s0le:6 --out save/rename/Qwen3-8B_s0le6.jsonl"""
import argparse, csv, hashlib, json, os, random, sys, time
from types import SimpleNamespace
import copy
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tasks', nargs='+', default=['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']); a = ap.parse_args()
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
EOS = mod_eos = None
LAB = re.compile(r'(label: )(\d+)(?=\n|$)')
def maps_for(ids, i):
    """identity + 3 fixed-point-free, counterbalanced maps within digit-length groups (rotation by an item-dependent shift)."""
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
STORED = {}
for b_tag, d_ in (('s0le:6', D_['s0le'] + '/m_helmet200_a100/helmet_6_len16384'), ('finals:13', D_['finals'] + '/m_helmet200_a100/helmet_13_len16384'),
                  ('s0le:3', D_['s0le'] + '/m_helmet200_a100/helmet_3_len16384'), ('finals:7', D_['finals'] + '/m_helmet200_a100/helmet_7_len16384')):
    for task in a.tasks:
        f = f'{d_}/{task}.jsonl'
        if os.path.exists(f):
            for x in map(json.loads, open(f)): STORED.setdefault((task, int(x['i'])), {})[b_tag] = str(x.get('parsed_output'))
@torch.no_grad()
def cand_lp(mod, pkv0, last_id, cands):
    """log P(' c' then a stop token) for each candidate label string, real cache path (deep-copied prefix cache)."""
    out = {}
    for c in cands:
        g = tok(' ' + c, add_special_tokens=False)['input_ids']
        pk = copy.deepcopy(pkv0); x = torch.tensor([[last_id] + g], device='cuda'); lg = fwd(mod, x, past_key_values=pk, use_cache=True).logits[0].float()
        lp = torch.log_softmax(lg, -1); s_ = sum(float(lp[j, g[j]]) for j in range(len(g))); s_ += float(torch.logsumexp(lp[len(g), NL], 0)); out[c] = s_
        del pk
    return out
os.makedirs(os.path.dirname(a.out), exist_ok=True)
done = {(json.loads(l)['tag'], json.loads(l)['task']) for l in open(a.out)} if os.path.exists(a.out) else set()
with open(a.out, 'a') as fo, torch.no_grad():                         # 12-02 fix: the prefill for cand_lp ran with autograd on -> OOM on L40S
    for tag in a.rows.split(','):
        mod = None
        for task in a.tasks:
            if (tag, task) in done: continue
            if mod is None: mod = ev.sample(arch_of(tag)); eos = mod.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
            t0 = time.time(); data = DATA[task]; gen = GEN[task]; seen = set(); recs = []
            for i, h, ids, ans, it in ITEMS[task]:
                if h in seen: continue
                seen.add(h)
                labs = [m_.group(2) for m_ in LAB.finditer(it['context'])] + [str(it['answer'])]
                MP = maps_for(labs, i); rec = dict(i=i, h=h, gold=str(it['answer']), maps=[], stored=STORED.get((task, i), {}))
                for k, mp in enumerate(MP):
                    it2 = dict(it); it2['context'] = LAB.sub(lambda m_: m_.group(1) + mp[m_.group(2)], it['context']); it2['answer'] = mp[str(it['answer'])]
                    enc = UH._tokenize(it2, data, tok, L, gen).to('cuda')
                    if k == 0: assert hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest() == h, 'identity map does not reproduce the stored prompt'
                    o = mod.generate(**enc, max_new_tokens=gen, do_sample=False, num_beams=1, temperature=1.0, eos_token_id=eos + NL, pad_token_id=tok.pad_token_id or eos[0])
                    text = tok.decode(o[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
                    mets, oth = data['post_process']({'output': data['system_template'].format(**it2) + text}, it2)
                    pred = str(oth.get('parsed_output')).strip()
                    # candidate wrong labels: this arm's identity error + the stored arms' identity errors; scored in their CURRENT (mapped) names and old names
                    rec['maps'].append(dict(k=k, gold=it2['answer'], pred=pred, ok=float(mets['exact_match']), n_tok=int(o.shape[1] - enc.input_ids.shape[1])))
                    wrong0 = {p for p in list(rec['stored'].values()) + ([rec['maps'][0]['pred']] if rec['maps'][0]['ok'] < 1 else []) if p and p != rec['gold'] and p in mp}
                    if wrong0:
                        pre = enc.input_ids[:, :-1]; pkv0 = mod(pre, use_cache=True, logits_to_keep=1).past_key_values
                        cands = sorted({w for w in wrong0} | {mp[w] for w in wrong0} | {it2['answer']})
                        rec['maps'][-1]['lp'] = cand_lp(mod, pkv0, int(enc.input_ids[0, -1]), cands); del pkv0
                recs.append(rec); torch.cuda.empty_cache()
            fo.write(json.dumps(dict(tag=tag, task=task, recs=recs)) + '\n'); fo.flush()
            acc = [np.mean([r['maps'][k]['ok'] for r in recs]) for k in range(4)]
            print(f'[rename] {tag} {task}: {len(recs)} distinct prompts; accuracy per map {np.round(acc, 3).tolist()} ({time.time() - t0:.0f} s)', flush=True)
        del mod
print('[rename] done', flush=True)
