"""E-0032 (rloop, C-0121) v2 (audit round 0 fix): --dtype float16 for the FP16 reference; production scoring factored into
contrast()/paired() and exercised by constant / oracle / reversed-label runners on the frozen prompts; answer-token boundary check per prompt;
--check-only (no model) runs the integrity checks and rescores stored records (--rescore files). Copy of t17_passage_order.py otherwise.
    python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155 --seed 95 [--out DIR]
Bundle = 2 paragraphs of one UltraChat assistant turn (original order) + disjoint distractor conversations. Per bundle: lengths {short,long} x
presentations {orig, swapped (slot contents swapped)} x label maps {0: A=in order/B=not, 1: reversed}. Real prefill (all but last token) + cached decode of the last token.
signed_contrast = logit(token meaning 'in order') - logit(token meaning 'not in order'); paired_score = 1 if contrast(orig) > contrast(swapped), .5 tie, 0 else."""
import argparse, csv, hashlib, json, os, sys, time, math
ap = argparse.ArgumentParser(); ap.add_argument('--one-item', action='store_true'); ap.add_argument('--arm', required=True); ap.add_argument('--budget', required=True); ap.add_argument('--dir', default=None); ap.add_argument('--idx', default=None)
ap.add_argument('--seed', type=int, default=95); ap.add_argument('--out', default=None); ap.add_argument('--n-bundles', type=int, default=128); ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=None)
ap.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16']); ap.add_argument('--check-only', action='store_true'); ap.add_argument('--rescore', nargs='*', default=[])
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
IDX = {'A': 0, 'B': 1}
def contrast(fab, lmap):   # production: signed contrast = logit(token meaning in-order) - logit(token meaning not-in-order) under label map lmap
    yes, no = LM[lmap]; return float(fab[IDX[yes]]) - float(fab[IDX[no]])
def paired(c_orig, c_sw): return 1.0 if c_orig > c_sw else (0.5 if c_orig == c_sw else 0.0)
def boundary_ok(txt, ids, lmap):
    yes, no = LM[lmap]
    assert txt.endswith('Answer ' + yes + ' if Passage 1 originally came before Passage 2 in the source text, otherwise answer ' + no + '.\nAnswer:'), 'label text'
    for c in 'AB':
        ext = tok(txt + ' ' + c, add_special_tokens=False)['input_ids']
        assert ext[:len(ids)] == ids and ext[len(ids):] == [tid[c]], ('answer-token boundary', c, ext[len(ids) - 2:])
    return True
# ---- model ----
import csv as _csv
arch_hash = cap_bytes = memory_bytes = None
CUDA = torch.cuda.is_available()
if not a.check_only:
  from accelerate import Accelerator
  from evaluator import LlamaEvaluator
  from model.kv_rotation import enable_kv_rotation, self_test
  from utils.func import process_dtype, get_net_info
  config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
  if a.dtype == 'float16':   # 16-bit KV = unquantized. fake_quant at 16 bits divides by range/65535, so values reach 65535 > float16 max 65504 -> inf/NaN on
    import importlib          # the cached decode (results/fp16_diag/diag2*.json). Pass >=16-bit KV through unchanged; lower bit widths are untouched.
    from quant.kivi_utils import new_pack as _np
    def _wrap(f):
        def g(inp, group_size, bits, along='channel', attention_mask=None, *r, **k):
            if isinstance(bits, int) and bits >= 16: return inp * _np._kivi_mask_to_bnh11t1(attention_mask) if attention_mask is not None else inp
            return f(inp, group_size, bits, along, attention_mask, *r, **k)
        return g
    for _mn in ('quant.kivi_utils.new_pack', 'model.kivi_utils', 'model.KIVICache', 'model.llama_kivi', 'model.qwen2_kivi', 'model.qwen3_kivi', 'model.mistral_kivi', 'model.gemma3_kivi'):
        try: _mm = importlib.import_module(_mn)
        except Exception: continue
        if hasattr(_mm, 'fake_quant'): _mm.fake_quant = _wrap(_mm.fake_quant)
    print('[t17v2] float16: >=16-bit KV fake-quant is identity', flush=True)
if not a.check_only:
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
                      datasets=['chat:gov_report'], dtype=process_dtype(a.dtype), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                      group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                      k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
  mod = ev.sample(arch); mod.eval()
HID = {}
if not a.check_only: mod.lm_head.register_forward_hook(lambda m_, i_, o_: HID.__setitem__('h', i_[0].detach()))
WAB = None
@torch.no_grad()
def run(ids, txt=None, b=None):
    global WAB
    if WAB is None: WAB = mod.lm_head.weight[[tid['A'], tid['B']]].float(); assert mod.lm_head.weight.dtype == getattr(torch, a.dtype), mod.lm_head.weight.dtype
    x = torch.tensor([ids], device='cuda')
    try: pkv = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    except TypeError: pkv = mod(x[:, :-1], use_cache=True, num_logits_to_keep=1).past_key_values
    assert pkv is not None and pkv.get_seq_length() >= len(ids) - 1, 'cache not used'
    lg = mod(x[:, -1:], past_key_values=pkv, use_cache=True).logits[0, -1].float(); del pkv
    assert HID['h'].dtype == getattr(torch, a.dtype), HID['h'].dtype
    fab = WAB @ HID['h'][0, -1].float()   # float32 A/B logits from the final hidden state (bf16 logits sit on a 0.125 grid)
    assert torch.isfinite(fab).all() and torch.isfinite(lg[[tid['A'], tid['B']]]).all(), ('non-finite logits', fab.tolist())
    return lg, fab
def score_bundle(i, runner=None):
    runner = runner or run
    b = bundle(i); mid, dh = long_mid(b); b['_mid'] = mid; recs = []
    for long in (False, True):
        for lmap in (0, 1):
            C = {}
            for sw in (False, True):
                txt = build(b, sw, lmap, long); ids = tok(txt, add_special_tokens=False)['input_ids']; assert len(ids) <= CAPTOK, len(ids); boundary_ok(txt, ids, lmap)
                if long: assert LO <= len(ids) <= HI, ('long length out of band', len(ids))
                t0 = time.time(); CUDA and torch.cuda.reset_peak_memory_stats(); lg, fab = runner(ids, txt, b); el = time.time() - t0
                fa = {'A': float(fab[0]), 'B': float(fab[1])}; con = contrast(fab, lmap)
                recs.append(dict(bundle=i, document_hash=b['doc_hash'], distractor_hashes=[sha(t)[:12] for _, t in b['distractors'][:len(dh)]] if long else [], distractor_conv_ids=dh if long else [],
                    source_offsets=b['offsets'], architecture_hash=arch_hash, arm=a.arm, budget=a.budget, cap_bytes=cap_bytes, memory_bytes=memory_bytes, label_map=lmap,
                    presentation='swapped' if sw else 'orig', length='long' if long else 'short', prompt_hash=sha(txt)[:16], context_tokens=len(ids), answer_token_ids=[tid['A'], tid['B']],
                    answer_logits=[fa['A'], fa['B']], answer_logits_model_dtype=[float(lg[tid['A']]), float(lg[tid['B']])], logit_dtype=f'float32 lm_head on {a.dtype} final hidden', model_dtype=a.dtype, generated_token=tok.decode([int(lg.argmax())]), signed_contrast=con, elapsed_seconds=el,
                    peak_memory_bytes=int(torch.cuda.max_memory_allocated()) if CUDA else None))
                C[sw] = con
            ps = paired(C[False], C[True])
            for r in recs[-2:]: r['paired_score'] = ps
    return recs
# known-answer controls through the PRODUCTION path (score_bundle -> contrast -> paired) on the frozen prompts, with fake runners
V = len(tok)
def _fake(fn):
    def r(ids, txt, b):
        fab = torch.tensor(fn(txt, b), dtype=torch.float32); lg = torch.full((V,), -1e4); lg[tid['A']], lg[tid['B']] = fab[0], fab[1]; return lg, fab
    return r
def _truth(txt, b):   # oracle reads the prompt: is slot 1 the first source paragraph, and which letter the instruction assigns to "in order"
    in_order = txt.startswith('[PASSAGE 1]\n' + b['p1'] + '\n[END PASSAGE 1]'); yes_letter = txt.rsplit('Answer ', 1)[1][0]; no_letter = 'B' if yes_letter == 'A' else 'A'
    return (yes_letter if in_order else no_letter)
KA = {'constant_gap': (_fake(lambda t, b: [0.7, 0.0]), 0.5), 'oracle': (_fake(lambda t, b: [3.0, 0.0] if _truth(t, b) == 'A' else [0.0, 3.0]), 1.0),
      'oracle_reversed_labels': (_fake(lambda t, b: [0.0, 3.0] if _truth(t, b) == 'A' else [3.0, 0.0]), 0.0)}
def known_answers(bundles):
    rep = {}
    for name, (fr, want) in KA.items():
        got = collections.Counter()
        for i in bundles:
            for r in score_bundle(i, fr): got[(r['label_map'], r['length'], r['paired_score'])] += 1
        bad = {str(k): v for k, v in got.items() if k[2] != want}
        rep[name] = dict(expected=want, counts={str(k): v for k, v in got.items()}, ok=not bad)
        assert not bad, ('known-answer failed', name, bad)
    return rep
import collections
KB = list(range(a.start, a.end if a.end is not None else a.n_bundles)) if (a.check_only and not a.one_item) else [0 if a.one_item else a.start]
ka_rep = known_answers(KB); print('[t17v2] known-answer controls ok on bundles', KB[0], '-', KB[-1], json.dumps(ka_rep)[:400], flush=True)
if a.check_only:
    out = a.out; os.makedirs(out, exist_ok=True); rs = {}
    PH = {}
    for f in a.rescore:
        R = [json.loads(l) for l in open(f)]; grp = collections.defaultdict(dict); nbad = collections.Counter()
        for r in R:
            c = contrast(r['answer_logits'], r['label_map']); nbad['contrast_mismatch'] += abs(c - r['signed_contrast']) > 1e-9
            nbad['token_ids'] += r['answer_token_ids'] != [tid['A'], tid['B']]
            grp[(r['bundle'], r['length'], r['label_map'])][r['presentation']] = (c, r['paired_score'])
            if r['bundle'] not in PH:
                b = bundle(r['bundle']); mid, _ = long_mid(b); b['_mid'] = mid
                PH[r['bundle']] = {(L, lm, sw): sha(build(b, sw, lm, L))[:16] for L in (False, True) for lm in (0, 1) for sw in (False, True)}
            nbad['prompt_hash'] += PH[r['bundle']][(r['length'] == 'long', r['label_map'], r['presentation'] == 'swapped')] != r['prompt_hash']
        for k, d in grp.items():
            ps = paired(d['orig'][0], d['swapped'][0]); nbad['paired_mismatch'] += (ps != d['orig'][1]) + (ps != d['swapped'][1])
        rs[os.path.basename(f)] = dict(records=len(R), **{k: int(v) for k, v in nbad.items()})
    json.dump(dict(known_answers=ka_rep, bundles_checked=[KB[0], KB[-1]], boundary_checked_prompts=len(KB) * 8, rescore=rs), open(f'{out}/integrity.json', 'w'), indent=1)
    tot = {k: sum(v.get(k, 0) for v in rs.values()) for k in ('contrast_mismatch', 'token_ids', 'prompt_hash', 'paired_mismatch')}
    print('[t17v2] check-only done; boundary-checked prompts', len(KB) * 8, 'rescore files', len(rs), 'mismatches', tot); sys.exit(0)
out = a.out or ('experiments/E-0032/results/one_item' if a.one_item else 'experiments/E-0032/results/full'); os.makedirs(out, exist_ok=True)
rng = [0] if a.one_item else range(a.start, a.end if a.end is not None else a.n_bundles)
allr = []
for i in rng:
    allr += score_bundle(i); print(f'[t17] bundle {i} done', flush=True)
tag = (f'{a.arm}_{a.dtype}_{a.budget}' if not a.dir else f'{a.arm}_{a.budget}_{os.path.basename(a.dir)[:12]}_i{a.idx}') + ('' if a.one_item else f'_b{rng.start}-{rng.stop}')
with open(f'{out}/{tag}.jsonl', 'w') as f:
    for r in allr: f.write(json.dumps(r) + '\n')
need = 'document_hash distractor_hashes source_offsets architecture_hash cap_bytes memory_bytes label_map presentation prompt_hash context_tokens answer_token_ids answer_logits generated_token signed_contrast paired_score elapsed_seconds peak_memory_bytes'.split()
assert all(k in r for r in allr for k in need); print('[t17] fields ok; records', len(allr), 'tokens', sorted({(r['length'], r['context_tokens']) for r in allr}))
