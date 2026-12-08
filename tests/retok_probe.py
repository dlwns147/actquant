"""12-02 R14 (Codex proposal 1): NEXT-BYTE DECISIONS UNDER EQUIVALENT TOKENIZATIONS. J's 16 docs, 4K: canonical prefix u vs a same-length
retokenized prefix v (disjoint adjacent pairs re-split into the lexicographically first alternative pair of ordinary tokens with identical
bytes); the canonical 512-token tail is fed through the quantized cache in 128-token chunks after each prefix. Byte action = argmax over
first bytes of the summed next-token probabilities (256 = termination / special). Score = mean of 1{a(u) = a(v) = observed next byte}
(minimize 1 - joint). Controls: canonical accuracy; identical-copy determinism check on doc 0. No benchmark data.
    python tests/retok_probe.py --rows fp16,s0le:3,finals:7,s0le:6,finals:13 --out save/retok/Qwen3-8B_retok.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a = ap.parse_args()
from accelerate import Accelerator
import utils.eval as UE
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator(); UE.KEEP_LAST_PREFILL = True
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
DOCS = []
for inp_, am_, _ in ev.train_loaders['chat:gov_report']:
    for i_ in range(inp_.shape[0]):
        assert bool(am_[i_].all()), 'padded document: the tail split below assumes none'; DOCS.append(inp_[i_])
print(f'[retok] {len(DOCS)} J documents of {DOCS[0].shape[0]} tokens', flush=True)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)


from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
# ---- byte map for every vocabulary id (byte-level BPE): GPT-2 bytes_to_unicode inverse ----
def b2u():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}
U2B = b2u(); NV = len(tok); SPECIAL = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
TB = {}
for t_, i_ in tok.get_vocab().items():
    if i_ in SPECIAL: continue
    try: TB[i_] = bytes(U2B[c] for c in t_)
    except KeyError: pass
B2T = {}
for i_, b_ in TB.items():
    if b_ not in B2T or i_ < B2T[b_]: B2T[b_] = i_
FIRST = torch.full((NV,), 256, dtype=torch.long)                        # 256 = termination / special / empty action
for i_, b_ in TB.items():
    if len(b_) > 0 and i_ < NV: FIRST[i_] = b_[0]
def retok(ids):
    """disjoint adjacent pairs left to right; where the pair's bytes admit another split into two ordinary tokens, take the lexicographically
    first alternative (id1, id2); special tokens untouched; byte string preserved exactly; length preserved."""
    out = list(ids); n_alt = 0; i = 0
    while i + 1 < len(out):
        a_, b_ = out[i], out[i + 1]
        if a_ in TB and b_ in TB:
            B = TB[a_] + TB[b_]; alts = sorted((B2T[B[:k]], B2T[B[k:]]) for k in range(1, len(B)) if B[:k] in B2T and B[k:] in B2T)
            alts = [p for p in alts if p != (a_, b_)]
            if alts: out[i], out[i + 1] = alts[0]; n_alt += 1
        i += 2
    assert b''.join(TB.get(t, b'?') for t in out if t in TB) == b''.join(TB.get(t, b'?') for t in ids if t in TB), 'byte string changed'
    return out, n_alt
VIEWS = []
for d in DOCS:
    ids = d.tolist(); pre, tail = ids[:-LT], ids[-LT:]; alt, n = retok(pre); VIEWS.append((pre, alt, tail, n))
print(f'[retok] altered pairs per doc: {[v[3] for v in VIEWS]} of ~{len(VIEWS[0][0]) // 2}', flush=True)
FIRSTc = FIRST.cuda()
@torch.no_grad()
def actions(mod, pre, tail):
    x = torch.tensor([pre], device='cuda'); o = fwd(mod, x, use_cache=True); pkv = o.past_key_values; acts, gaps = [], []
    for c in range(0, LT, 128):
        y = torch.tensor([tail[c:c + 128]], device='cuda')
        try: lg = mod(y, past_key_values=pkv, use_cache=True, logits_to_keep=y.shape[1])
        except TypeError: lg = mod(y, past_key_values=pkv, use_cache=True, num_logits_to_keep=y.shape[1])
        pkv = lg.past_key_values; z = lg.logits[0].float()[:, :NV]
        p = torch.exp(z - z.max(-1, keepdim=True).values); bucket = torch.zeros(z.shape[0], 257, device='cuda').index_add_(1, FIRSTc[:z.shape[1]], p)
        top2 = torch.log(bucket + 1e-30).topk(2, -1); acts.append(top2.indices[:, 0]); gaps.append(top2.values[:, 0] - top2.values[:, 1])
    del pkv; return torch.cat(acts).cpu(), torch.cat(gaps).cpu()
fp_ = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
D_ = {'s0le': f'save/awq_table/2611231600_{m}_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le', 'finals': f'save/awq_table/2611101700_{m}_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'}
def arch_of(t):
    if t == 'fp16': return json.loads(fp_)
    if t.startswith('path='): d_, i_ = t[5:].rsplit('#', 1)
    else: w_, i_ = t.split(':'); d_ = D_[w_]
    return json.loads(next(r for r in csv.DictReader(open(d_ + '/archs.csv')) if r['idx'] == i_)['arch_json'])
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {json.loads(l)['tag'] for l in open(a.out)} if os.path.exists(a.out) else set()
with open(a.out, 'a') as fo:
    for tag in a.rows.split(','):
        if tag in done: continue
        t0 = time.time(); mod = ev.sample(arch_of(tag)); rec = []
        for di, (pre, alt, tail, n) in enumerate(VIEWS):
            y = torch.tensor([TB[t][0] if (t in TB and len(TB[t]) > 0) else 256 for t in tail[1:]] + [256])   # observed next byte at each tail position (last: unscored)
            au, gu = actions(mod, pre, tail); av, gv = actions(mod, alt, tail); ac, _ = actions(mod, pre, tail) if di == 0 else (au, None)
            assert torch.equal(ac, au), 'identical-copy control failed (nondeterminism)'
            ok_u = (au[:-1] == y[:-1]); ok_v = (av[:-1] == y[:-1])
            rec.append(dict(doc=di, n_alt=n, acc_can=float(ok_u.float().mean()), acc_alt=float(ok_v.float().mean()), joint=float((ok_u & ok_v).float().mean()),
                            agree=float((au == av).float().mean()), gap_can=float(gu.mean()), gap_alt=float(gv.mean())))
        row = dict(tag=tag, **{k: float(np.mean([r[k] for r in rec])) for k in ('acc_can', 'acc_alt', 'joint', 'agree', 'gap_can', 'gap_alt')}, docs=rec, sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        print(f"[retok] {tag}: canonical {row['acc_can']:.4f} alt {row['acc_alt']:.4f} JOINT {row['joint']:.4f} agree {row['agree']:.4f} gaps {row['gap_can']:.2f}/{row['gap_alt']:.2f} ({row['sec']} s)", flush=True)
print('[retok] done', flush=True)
