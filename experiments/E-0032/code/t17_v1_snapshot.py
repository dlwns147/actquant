"""E-0032 (rloop, C-0121): long-context passage-order score. New entry point.
    python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155 --seed 95 [--out DIR]
Bundle = 2 paragraphs of one UltraChat assistant turn (original order) + disjoint distractor conversations. Per bundle: lengths {short,long} x
presentations {orig, swapped (slot contents swapped)} x label maps {0: A=in order/B=not, 1: reversed}. Real prefill (all but last token) + cached decode of the last token.
signed_contrast = logit(token meaning 'in order') - logit(token meaning 'not in order'); paired_score = 1 if contrast(orig) > contrast(swapped), .5 tie, 0 else."""
import argparse, csv, hashlib, json, os, sys, time, math
ap = argparse.ArgumentParser(); ap.add_argument('--one-item', action='store_true'); ap.add_argument('--arm', required=True); ap.add_argument('--budget', required=True); ap.add_argument('--dir', default=None); ap.add_argument('--idx', default=None)
ap.add_argument('--seed', type=int, default=95); ap.add_argument('--out', default=None); ap.add_argument('--n-bundles', type=int, default=128); ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=None)
a = ap.parse_args()
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from transformers import AutoTokenizer
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
LO, HI, CAPTOK, PER_BUNDLE_CONV = 12000, 14000, 16384, 60
# ---- manifest ----
df = pd.read_parquet('data_local/ultrachat/test_sft.parquet'); seen = set(); convs = []
for pid, msgs in zip(df['prompt_id'], df['messages']):
    t = '\n'.join(x['content'] for x in msgs); h = sha(t)
    if h in seen: continue
    seen.add(h); convs.append((sha(f'{a.seed}|{h}'), pid, msgs))
convs.sort(key=lambda x: x[0])
def paras(msgs):
    for k, x in enumerate(msgs):
        if x['role'] == 'assistant':
            ps = [p.strip() for p in x['content'].split('\n') if p.strip()]
            return ps, k
    return [], -1
anchors, ptr = [], 0
while len(anchors) < a.n_bundles:
    h, pid, msgs = convs[ptr]; ptr += 1; ps, k = paras(msgs)
    if len(ps) >= 2 and len(ps[0].split()) >= 25 and len(ps[1].split()) >= 25 and len(ps[0].split()) + len(ps[1].split()) <= 600: anchors.append((h, pid, msgs, ps[0], ps[1], k, ptr - 1))
pool = convs[ptr:]; used = {x[1] for x in anchors}
def bundle(i):
    h, pid, msgs, p1, p2, k, rk = anchors[i]; dc = pool[i * PER_BUNDLE_CONV:(i + 1) * PER_BUNDLE_CONV]
    return dict(i=i, pid=pid, p1=p1, p2=p2, distractors=[(d[1], '\n'.join(x['content'] for x in d[2])) for d in dc], doc_hash=sha(p1 + '\x00' + p2)[:16],
                offsets=dict(conv_sorted_rank=rk, anchor_prompt_id=pid, assistant_turn=k, p1_chars=[0, len(p1)], p2_chars=[len(p1) + 1, len(p1) + 1 + len(p2)]))
LM = {0: ('A', 'B'), 1: ('B', 'A')}   # label map -> (token meaning in-order, token meaning not-in-order)
def build(b, swapped, lmap, long):
    s1, s2 = (b['p2'], b['p1']) if swapped else (b['p1'], b['p2'])
    head = '[PASSAGE 1]\n' + s1 + '\n[END PASSAGE 1]\n\n[PASSAGE 2]\n' + s2 + '\n[END PASSAGE 2]\n\n'
    yes, no = LM[lmap]
    q = ('Are these two passages in their original order? Answer ' + yes + ' if Passage 1 originally came before Passage 2 in the source text, otherwise answer ' + no + '.\nAnswer:')
    mid = ''
    if long: mid = b['_mid']
    return head + mid + q
def long_mid(b):
    base = len(tok(build(dict(b, _mid=''), False, 0, False), add_special_tokens=False)['input_ids']) + 40
    txt, n = [], 0; target = 13000 - base
    for pid, t in b['distractors']:
        ids = len(tok(t, add_special_tokens=False)['input_ids'])
        if n + ids > target:
            rem = target - n; t = tok.decode(tok(t, add_special_tokens=False)['input_ids'][:max(rem, 0)]); txt.append('[DISTRACTOR]\n' + t + '\n[END DISTRACTOR]\n\n'); break
        txt.append('[DISTRACTOR]\n' + t + '\n[END DISTRACTOR]\n\n'); n += ids
    return ''.join(txt), [d[0] for d in b['distractors'][:len(txt)]]
tid = {c: (lambda g: (g.__len__() == 1 or (_ for _ in ()).throw(AssertionError(('multi-token', c, g)))) and g[0])(tok(' ' + c, add_special_tokens=False)['input_ids']) for c in 'AB'}
# ---- model ----
import csv as _csv
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype, get_net_info
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ARMS = {'knap': (f'save/awq_table/2611101700_{m}_{T_}_finals', {'4.548': '1', '5.155': '7', '5.357': '9', '5.762': '13'}),
        's0le': (f'save/awq_table/2611231600_{m}_{T_}_s0le', {'4.548': '0', '5.155': '3', '5.357': '4', '5.762': '6'})}
if a.arm == 'fp16':
    arch = json.loads(next(r for r in _csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']); cap_bytes = None
else:
    d, idx = (a.dir, a.idx) if a.dir else (ARMS[a.arm][0], ARMS[a.arm][1][a.budget])
    row = next(r for r in _csv.DictReader(open(d + '/archs.csv')) if r['idx'] == idx); assert row['budget'] == a.budget, row['budget']; arch = json.loads(row['arch_json'])
    cap_bytes = int(math.floor(float(a.budget) * 2 ** 30))
memory_bytes = int(round(get_net_info(arch, config, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory']))
if cap_bytes is not None: assert memory_bytes <= cap_bytes, ('over cap', memory_bytes, cap_bytes)
arch_hash = sha(json.dumps(arch, sort_keys=True))[:16]
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
mod = ev.sample(arch); mod.eval()
HID = {}
mod.lm_head.register_forward_hook(lambda m_, i_, o_: HID.__setitem__('h', i_[0].detach()))
WAB = None
@torch.no_grad()
def run(ids):
    global WAB
    if WAB is None: WAB = mod.lm_head.weight[[tid['A'], tid['B']]].float()
    x = torch.tensor([ids], device='cuda')
    try: pkv = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    except TypeError: pkv = mod(x[:, :-1], use_cache=True, num_logits_to_keep=1).past_key_values
    assert pkv is not None and pkv.get_seq_length() >= len(ids) - 1, 'cache not used'
    lg = mod(x[:, -1:], past_key_values=pkv, use_cache=True).logits[0, -1].float(); del pkv
    fab = WAB @ HID['h'][0, -1].float()   # float32 A/B logits from the final hidden state (bf16 logits sit on a 0.125 grid)
    return lg, fab
def score_bundle(i):
    b = bundle(i); mid, dh = long_mid(b); b['_mid'] = mid; recs = []
    for long in (False, True):
        for lmap in (0, 1):
            C = {}
            for sw in (False, True):
                txt = build(b, sw, lmap, long); ids = tok(txt, add_special_tokens=False)['input_ids']; assert len(ids) <= CAPTOK, len(ids)
                if long: assert LO <= len(ids) <= HI, ('long length out of band', len(ids))
                t0 = time.time(); torch.cuda.reset_peak_memory_stats(); lg, fab = run(ids); el = time.time() - t0
                yes, no = LM[lmap]; fa = {'A': float(fab[0]), 'B': float(fab[1])}; ly, ln = fa[yes], fa[no]; con = ly - ln
                recs.append(dict(bundle=i, document_hash=b['doc_hash'], distractor_hashes=[sha(t)[:12] for _, t in b['distractors'][:len(dh)]] if long else [], distractor_conv_ids=dh if long else [],
                    source_offsets=b['offsets'], architecture_hash=arch_hash, arm=a.arm, budget=a.budget, cap_bytes=cap_bytes, memory_bytes=memory_bytes, label_map=lmap,
                    presentation='swapped' if sw else 'orig', length='long' if long else 'short', prompt_hash=sha(txt)[:16], context_tokens=len(ids), answer_token_ids=[tid['A'], tid['B']],
                    answer_logits=[fa['A'], fa['B']], answer_logits_bf16=[float(lg[tid['A']]), float(lg[tid['B']])], logit_dtype='float32 lm_head on bf16 final hidden', model_dtype='bfloat16', generated_token=tok.decode([int(lg.argmax())]), signed_contrast=con, elapsed_seconds=el,
                    peak_memory_bytes=int(torch.cuda.max_memory_allocated())))
                C[sw] = con
            ps = 1.0 if C[False] > C[True] else (0.5 if C[False] == C[True] else 0.0)
            for r in recs[-2:]: r['paired_score'] = ps
    return recs
# known-answer controls on synthetic contrasts
def pscore(o, s): return 1.0 if o > s else (0.5 if o == s else 0.0)
assert pscore(0, 0) == .5 and pscore(1, -1) == 1 and pscore(-1, 1) == 0
out = a.out or ('experiments/E-0032/results/one_item' if a.one_item else 'experiments/E-0032/results/full'); os.makedirs(out, exist_ok=True)
rng = [0] if a.one_item else range(a.start, a.end if a.end is not None else a.n_bundles)
allr = []
for i in rng:
    allr += score_bundle(i); print(f'[t17] bundle {i} done', flush=True)
tag = (f'{a.arm}_{a.budget}' if not a.dir else f'{a.arm}_{a.budget}_{os.path.basename(a.dir)[:12]}_i{a.idx}') + ('' if a.one_item else f'_b{rng.start}-{rng.stop}')
with open(f'{out}/{tag}.jsonl', 'w') as f:
    for r in allr: f.write(json.dumps(r) + '\n')
need = 'document_hash distractor_hashes source_offsets architecture_hash cap_bytes memory_bytes label_map presentation prompt_hash context_tokens answer_token_ids answer_logits generated_token signed_contrast paired_score elapsed_seconds peak_memory_bytes'.split()
assert all(k in r for r in allr for k in need); print('[t17] fields ok; records', len(allr), 'tokens', sorted({(r['length'], r['context_tokens']) for r in allr}))
