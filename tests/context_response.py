"""CONTEXT-RESPONSE FIDELITY (PROJECT.md 11-26, registered before any value). A prose loss is dominated by local fluency, so it under-prices the
parts that carry far context. Response: r(M)_t = log p_M(. | c_t) - log p_M(. | c'_t), where c' = the same sequence with the OLDEST HALF of the
document context replaced by the same positions of the next document (same length, same positions, same scored tail). The reading is the
teacher-Fisher distance between the responses of the compressed model and FP16, with the teacher's distribution under c as weights:
    R_t = sqrt( Var_{y ~ p_FP(.|c)} [ r(q)_t(y) - r(FP)_t(y) ] ),   R = mean over the scored tokens (no constant tuned; 1/2 power as 4b).
Protocol = the stage-2 search protocol (16 documents, 4096 tokens, last 512 strided at 128 through the quantized cache). J of the same run is
stored next to it. One model per run; configs from the archs.csv of the given dirs (idx order), sharded.
    python tests/context_response.py --dirs d1 d2 --name Qwen3-8B --out save/ctxresp/Qwen3-8B.jsonl --shard 0 --n_shard 1 (awq_table.sh script mode)"""
import argparse, csv, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p = argparse.ArgumentParser()
p.add_argument('--dirs', nargs='+', required=True); p.add_argument('--name', required=True); p.add_argument('--out', required=True)
p.add_argument('--shard', type=int, default=0); p.add_argument('--n_shard', type=int, default=1); p.add_argument('--limit', type=int, default=0)
p.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123])
a = p.parse_args()
from accelerate import Accelerator
import evaluator as EV, utils.eval as UE
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.data import chat_affixes, get_tokenizer
from utils.func import process_dtype
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen')
cfgf = {'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]
config = json.load(open(cfgf))[m]; LT = 512; SEQ = 4096
pre, post = chat_affixes(get_tokenizer(f'{pth}/{m}', use_fast=True)); s0 = len(pre); ctx = SEQ - LT - len(pre) - len(post); e0 = s0 + ctx // 2
STASH, orig_gl, CAP = {}, EV.get_logits, []
def gl(model, loader, **kw):
    A = orig_gl(model, loader, **kw)
    L = [tuple(x for x in b) for b in loader]; n = len(L); B = []
    for i, (ids, am, lab) in enumerate(L):
        ids2 = ids.clone(); ids2[:, s0:e0] = L[(i + 1) % n][0][:, s0:e0]; B.append((ids2, am, lab))
    STASH['loader'] = B; STASH['dense'] = orig_gl(model, B, **kw); STASH['n'] = n; return A
EV.get_logits = gl
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
                    seqlen=SEQ, min_seqlen=8192, n_sample=128, datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'),
                    bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]}, group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
                    residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT,
                    awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
ds = next(iter(ev.train_loaders)); n_docs = STASH['n']; tA = ev.dense_logits[ds]; tB = STASH['dense']
ev.train_loaders['swap'] = STASH['loader']; ev.dense_logits['swap'] = tB
class CapJSD(torch.nn.Module):
    def __init__(self, *x, **k): super().__init__(); self.j = OrigJSD()
    def forward(self, q, p_):
        CAP.append(q.detach().float().cpu() if len(CAP) < n_docs else q.detach())
        return self.j(q, p_)
OrigJSD = UE.JSD; UE.JSD = CapJSD
print(f'[ctx] {m}: {n_docs} documents, swap positions [{s0}, {e0}) of {SEQ}, scored last {LT}', flush=True)
@torch.no_grad()
def score():
    R, mag, J = [], [], []
    for i in range(n_docs):
        qA, qB = CAP[i].to('cuda').log_softmax(-1), CAP[n_docs + i].float().log_softmax(-1); pA, pB = tA[i][0].to('cuda').float().log_softmax(-1), tB[i][0].to('cuda').float().log_softmax(-1)
        rr, mm = [], []
        for c in range(0, qA.shape[0], 128):
            s = slice(c, c + 128); w = pA[s].exp(); d = (qA[s] - qB[s]) - (pA[s] - pB[s]); dp = pA[s] - pB[s]
            f = lambda z: ((w * z * z).sum(-1) - (w * z).sum(-1) ** 2).clamp_min(0).sqrt()
            rr.append(f(d)); mm.append(f(dp))
        R.append(float(torch.cat(rr).mean())); mag.append(float(torch.cat(mm).mean()))
    return R, mag
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv'))][a.shard::a.n_shard]; todo = [(d, r) for d, r in todo if (d, r['idx']) not in done]
if a.limit: todo = todo[:a.limit]
import time
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); CAP.clear(); arch = json.loads(r['arch_json'])
        mod = ev.sample(arch); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')
        R, mag = score(); row = dict(dir=d, idx=r['idx'], J={k: float(x) for k, x in v.items()}, R=R, mag=mag, sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); print(f'[ctx] {n_ + 1}/{len(todo)} {os.path.basename(d)[:40]} {r["idx"]}: J {list(row["J"].values())} R {np.mean(R):.4f} response {np.mean(mag):.4f} {row["sec"]} s', flush=True)
print('[ctx] done', flush=True)
