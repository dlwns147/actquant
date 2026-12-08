"""12-02 R10 SPECTRAL (a 4K SCREEN: J's 4096-token documents, not deployment length -- P1 review) RECURRENT-CONTRAST METRIC (Codex R10; registered in PROJECT.md). In J's own forward (16 gov_report docs, prefill into the
quantized cache, last 512 tokens in 128-token chunks) capture the final-norm hidden states; D = candidate - FP16 (T x d). Centered logit error
E = D U^T P exactly. S = mean_doc lambda_max(D G D^T / T), G = U^T P U (worst unit vocabulary contrast, recurrent across positions);
controls on the same forward: TR = trace (= ||E||_F^2 / T, unweighted centered logit MSE -- Claude R10 section 0: J discounts confident-token
errors by ~exp(-margin)), PERM = lambda_max after independently permuting each error row's vocabulary coordinates (destroys recurrence);
H3 (Claude): signed margin error dm = (u_top - u_2)^T D on the confident half of tail positions (teacher margin > median), stored per token; diagnostics g1share (alignment of the top contrast with G's top eigenvector) and toppos (largest single-position weight in the top eigvec).
    python tests/spec_probe.py --rows_file save/rule/panel_rows.json --part 0/2 --out save/spec/Qwen3-8B_S_p0.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows_file', required=True); ap.add_argument('--part', default='0/1'); ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True)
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
print(f'[aoe] {len(DOCS)} J documents of {DOCS[0].shape[0]} tokens', flush=True)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)

FN = {}
def hook_norm(mod):
    if id(mod) in FN: return
    def h(m_, i_, o_):
        if CAP['on']: CAP['h'].append(o_[0].detach().float())
    mod.model.norm.register_forward_hook(h); FN[id(mod)] = 1
CAP = {'on': False, 'h': []}
@torch.no_grad()
def finals(arch):
    mod = ev.sample(arch); hook_norm(mod); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')
    H = []
    for d in DOCS:
        x = d.view(1, -1).cuda(); pre, tail = x[:, :-LT], x[:, -LT:]
        o = fwd(mod, pre, use_cache=True); pkv = o.past_key_values; CAP['on'] = True; CAP['h'] = []
        for c in range(0, LT, 128): o = fwd(mod, tail[:, c:c + 128], past_key_values=pkv, use_cache=True); pkv = o.past_key_values
        CAP['on'] = False; H.append(torch.cat(CAP['h'], 0)); del o, pkv
    return torch.stack(H), float(list(v.values())[0]), mod
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']; fa = json.loads(fp)
TH, JT, mod0 = finals(fa)
U = mod0.lm_head.weight.detach().float()                      # V x d (unchanged by W quantization: lm_head is not searched)
V_ = U.shape[0]; u1 = U.sum(0, keepdim=True); G = U.T @ U - u1.T @ u1 / V_  # G = U^T P U, d x d
ev_, evec = torch.linalg.eigh(G); g1 = evec[:, -1]
TL = TH @ U.T; top2 = TL.topk(2, -1); TM = (top2.values[..., 0] - top2.values[..., 1]); TOK = top2.indices   # teacher margins / top-2 ids per tail position
CONF = TM > TM.median()                                                                                   # H3: confident tail (teacher-defined, same set for every config)
DIRS = U[TOK[..., 0]] - U[TOK[..., 1]]                                                                   # (docs, T, d): u_top - u_2 per position
del TL
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump({'m_all': TM.tolist()}, open(a.out + '.teacher_margins.json', 'w')) if a.part.startswith('0/') else None
print(f'[spec] teacher final states {tuple(TH.shape)}, J(FP16 path) {JT:.5f}; G top eigenvalue share {float(ev_[-1] / ev_.sum()):.3f}', flush=True)
gen = torch.Generator(device='cuda').manual_seed(0)
def scores(D):
    out = dict(S=[], TR=[], PERM=[], g1share=[], toppos=[])
    for d in range(D.shape[0]):
        X = D[d]; T = X.shape[0]; M_ = X @ G @ X.T / T; w, Q = torch.linalg.eigh(M_)
        out['S'].append(float(w[-1])); out['TR'].append(float(torch.trace(M_)))
        q = Q[:, -1]; r = X.T @ q; out['g1share'].append(float((g1 @ (G @ r)) ** 2 / ((G @ r) @ (G @ r)).clamp_min(1e-30)))
        out['toppos'].append(float((q ** 2).max()))
        E = (X @ U.T); E = E - E.mean(-1, keepdim=True)        # T x V centered logit error, exact
        idx = torch.argsort(torch.rand(E.shape, generator=gen, device='cuda'), dim=1); Ep = torch.gather(E, 1, idx)
        out['PERM'].append(float(torch.linalg.eigvalsh(Ep @ Ep.T / T)[-1])); del E, Ep, idx
    dm = (DIRS * D).sum(-1)                                                                               # signed margin error (exact; lm_head unquantized)
    out['dm_conf'] = [dm[d][CONF[d]].tolist() for d in range(D.shape[0])]; out['m_conf'] = [TM[d][CONF[d]].tolist() for d in range(D.shape[0])]
    out['dm_all'] = [dm[d].tolist() for d in range(D.shape[0])]                                         # P1 review: all-position control for the H3 2x2 (all vs confident x zero vs fitted drift)
    out['mu_conf'] = [float(dm[d][CONF[d]].mean()) for d in range(D.shape[0])]; out['sd_conf'] = [float(dm[d][CONF[d]].std()) for d in range(D.shape[0])]
    return {k: ((float(np.mean(v)) if k not in ('dm_conf', 'm_conf', 'dm_all') else None), v) for k, v in out.items()}
tags = ['fp16'] + [f'path={d}#{i}' for d, i, _ in json.load(open(a.rows_file))]
k_, n_ = map(int, a.part.split('/')); tags = tags[k_::n_]
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {json.loads(l)['tag'] for l in open(a.out)} if os.path.exists(a.out) else set()
with open(a.out, 'a') as fo:
    for tag in tags:
        if tag in done: continue
        t0 = time.time()
        if tag == 'fp16': SH, J = TH, JT
        else:
            d_, i_ = tag[5:].rsplit('#', 1); SH, J, _ = finals(json.loads(next(r for r in csv.DictReader(open(d_ + '/archs.csv')) if r['idx'] == i_)['arch_json']))
        sc = scores(SH - TH)
        row = dict(tag=tag, J=J, **{k: v[0] for k, v in sc.items() if v[0] is not None}, per_doc={k: v[1] for k, v in sc.items()}, sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        print(f"[spec] {tag[-60:]}: J {J:.5f} S {row['S']:.4g} TR {row['TR']:.4g} PERM {row['PERM']:.4g} g1share {row['g1share']:.3f} toppos {row['toppos']:.3f} ({row['sec']} s)", flush=True)
print('[spec] done', flush=True)
