"""MULTI-ASPECT METRIC PROBE (PROJECT.md 11-26, registered before any pool value). One pass per config measures, next to J on the stage-2 documents
(16 gov_report documents, 4096 tokens, last 512 through the quantized cache), the SAME readings on three other sources -- wikitext2 and c4 (4096, 16
documents each, chat wrapper) and gov_report at 16384 tokens (8 documents) -- and, on the gov 4K tokens, readings of other aspects of the output change:
reverse KL, entropy gap, cosine of the centred logits (direction), norm ratio, top-10 overlap, tempered JSD (T = 0.5, 2). Nothing is tuned. The
teacher logits of every source are stored at construction; stats are reduced to per-document means, so the files stay small.
    python tests/multi_metric.py --dirs ... --name Qwen3-8B --out save/multimetric/Qwen3-8B.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--n_shard', type=int, default=1); ap.add_argument('--long', type=int, default=16384); ap.add_argument('--mem_frac', type=float, default=0.45)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123])
ap.add_argument('--gov_only', action='store_true', help='11-27: only the stage-2 gov 4K source (no wikitext2 / c4 / gov16k; ~3x faster)')
ap.add_argument('--all', action='store_true', help='11-26: measure every row of --dirs (no RULER-label / knapsack / grid filter; wcurse.py)'); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)                 # a shared GPU: this process can only run out of memory itself
from accelerate import Accelerator
import evaluator as EV, utils.eval as UE
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.data import get_chat_loader, get_tokenizer
from utils.func import process_dtype
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]))[m]
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); XL, ORDER, orig_gl = {}, [], EV.get_logits
def extra_loaders():
    if a.gov_only: XL['_none'] = []; return
    for nm, ds, n, sl, mn in (('wikitext2', 'chat:wikitext2', 512, SEQ, 0), ('c4', 'chat:c4', 64, SEQ, 0), ('gov16k', 'chat:gov_report', 8, a.long, a.long)):
        L = get_chat_loader(ds, seed=0, n_sample=n, tokenizer=tok, seqlen=sl, min_seqlen=mn, train=True, model=f'{pth}/{m}', answer_tokens=LT)
        XL[nm] = [tuple(x.to('cuda') for x in b) for b in L][:16]
D = {}
def gl(model, loader, **kw):
    A = orig_gl(model, loader, **kw)
    if not XL:
        extra_loaders()
        for nm, L in XL.items():
            if L: D[nm] = orig_gl(model, L, **{**kw, 'store_device': 'cpu'}); torch.cuda.empty_cache()
    return A
EV.get_logits = gl; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
ds0 = next(iter(ev.train_loaders)); sizes = {ds0: len(ev.train_loaders[ds0])}
for nm, L in XL.items():
    if L: ev.train_loaders[nm] = L; ev.dense_logits[nm] = D[nm]; sizes[nm] = len(L)
cum, acc_ = [], 0
for nm, s in sizes.items(): acc_ += s; cum.append((acc_, nm))
CAP, OrigJSD = [], UE.JSD
class CapJSD(torch.nn.Module):
    def __init__(self, *x, **k): super().__init__(); self.j = OrigJSD()
    @torch.no_grad()
    def forward(self, q, p_):
        out = self.j(q, p_); i = len(CAP); nm = next(n_ for c, n_ in cum if i < c); lq, lp = q.float().log_softmax(-1), p_.float().log_softmax(-1); pq, pp = lq.exp(), lp.exp()
        mm = (0.5 * (pq + pp)).clamp_min(1e-7).log(); r = dict(jsd=(0.5 * ((pq * (lq - mm)).sum(-1) + (pp * (lp - mm)).sum(-1))).clamp_min(0))
        r['root'] = r['jsd'].sqrt()
        if nm == ds0:
            cq, cp = q.float() - q.float().mean(-1, keepdim=True), p_.float() - p_.float().mean(-1, keepdim=True)
            r['kl_qp'] = (pq * (lq - lp)).sum(-1); r['dH'] = (-(pq * lq).sum(-1) + (pp * lp).sum(-1)); r['cos'] = 1 - (cq * cp).sum(-1) / (cq.norm(dim=-1) * cp.norm(dim=-1)); r['norm'] = (cq.norm(dim=-1) / cp.norm(dim=-1) - 1).abs()
            t10 = lambda z: z.topk(10, -1).indices; a_, b_ = t10(lq), t10(lp); r['top10'] = 1 - (a_.unsqueeze(-1) == b_.unsqueeze(-2)).any(-1).float().mean(-1)
            for T in (0.5, 2.0):
                tq, tp = (q.float() / T).log_softmax(-1), (p_.float() / T).log_softmax(-1); mt = (0.5 * (tq.exp() + tp.exp())).clamp_min(1e-7).log(); r[f'jsdT{T}'] = (0.5 * ((tq.exp() * (tq - mt)).sum(-1) + (tp.exp() * (tp - mt)).sum(-1))).clamp_min(0)
        CAP.append((nm, {k: float(v.mean()) for k, v in r.items()})); return out
UE.JSD = CapJSD; UE.KEEP_LAST_PREFILL = True      # prefill keeps only its last logit: same scored positions, no 4.5 GB prompt logits
os.makedirs(os.path.dirname(a.out), exist_ok=True)
done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv'))]; keep = []
for d, r in todo:                                                        # only configs with a RULER label
    e = [f'{d}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl', f'{d}/m_rot_s1/result_{r["idx"]}.json']
    if a.all or (any(os.path.exists(x) for x in e) and not (r.get('who') or '').startswith(('knap', 'grid'))): keep.append((d, r))
todo = [(d, r) for d, r in keep[a.shard::a.n_shard] if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
print(f'[mm] {m}: {len(todo)} configs; sources {sizes}; GPU cap {a.mem_frac * 79.3:.0f} GB', flush=True)
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); CAP.clear(); arch = json.loads(r['arch_json']); mod = ev.sample(arch); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')
        S = {}
        for nm, st in CAP: S.setdefault(nm, []).append(st)
        row = dict(dir=d, idx=r['idx'], sec=round(time.time() - t0, 1), src={nm: {k: [x[k] for x in L] for k in L[0]} for nm, L in S.items()}); fo.write(json.dumps(row) + '\n'); fo.flush()
        if (n_ < 3 or n_ % 10 == 0) and a.gov_only: print(f'[mm] {n_ + 1}/{len(todo)} {r["idx"]} J {np.mean(row["src"][ds0]["jsd"]):.4f} {row["sec"]} s', flush=True)
        elif n_ < 3 or n_ % 10 == 0: print(f'[mm] {n_ + 1}/{len(todo)} {r["idx"]} J {np.mean(row["src"][ds0]["jsd"]):.4f} wt {np.mean(row["src"]["wikitext2"]["jsd"]):.4f} c4 {np.mean(row["src"]["c4"]["jsd"]):.4f} gov16k {np.mean(row["src"]["gov16k"]["jsd"]):.4f} {row["sec"]} s', flush=True)
print('[mm] done', flush=True)
