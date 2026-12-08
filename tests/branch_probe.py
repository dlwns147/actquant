"""12-02 R12 BRANCH-INTERVENTION ERROR VARIANCE D (Codex R12; Claude review: mean-ablation added as the on-distribution form, zero-ablation
as proposed). J's 16 docs, 4K, prefill + last 512 tokens in 128-token chunks (real cache path). For each document one block l (seed 0) gets
binary gates on its attention write and MLP write (all positions, prefill and tail); final-norm states of the candidate and FP16 under the
same gate; e = P U (h_q - h_fp). Walsh coefficients over the 4 gate states: D = (|cA|^2 + |cM|^2 + |cAM|^2) / V (minimize); TR = intact
centred-logit error (control); per-coefficient energies stored for the ablation diagnostics. Mean-ablation replaces a write by its mean over
the document's positions in the SAME model's intact run.
    python tests/branch_probe.py --rows_file save/rule/panel_rows.json --part 0/2 --out save/branch/Qwen3-8B_D_p0.jsonl"""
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
print(f'[branch] {len(DOCS)} J documents of {DOCS[0].shape[0]} tokens', flush=True)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)


G_ = {'gate': None, 'mean': None, 'mode': 'zero', 'cap': None, 'on': False, 'h': [], 'layer': -1}
HK = {}
def install(mod):
    if id(mod) in HK: return
    def mk(kind):
        def h(m_, i_, o_):
            if m_._br_layer != G_['layer']: return o_
            out = o_[0] if isinstance(o_, tuple) else o_
            if G_['cap'] is not None:                                   # intact run: accumulate this block's branch write (for mean-ablation)
                G_['cap'][kind] = G_['cap'].get(kind, 0) + out.detach().float().sum((0, 1)); G_['cap'][kind + '_n'] = G_['cap'].get(kind + '_n', 0) + out.shape[1]
                return o_
            g = G_['gate']
            if g is None or g[kind] == 1: return o_
            rep = torch.zeros_like(out) if G_['mode'] == 'zero' else G_['mean'][kind].to(out.dtype).view(1, 1, -1).expand_as(out).contiguous()
            return (rep,) + tuple(o_[1:]) if isinstance(o_, tuple) else rep
        return h
    for l, layer in enumerate(mod.model.layers):
        layer.self_attn._br_layer = l; layer.mlp._br_layer = l
        layer.self_attn.register_forward_hook(mk('a')); layer.mlp.register_forward_hook(mk('m'))
    def hn(m_, i_, o_):
        if G_['on']: G_['h'].append(o_[0].detach().float())
    mod.model.norm.register_forward_hook(hn); HK[id(mod)] = 1
NL = len(config['linear']) if False else 36
BLOCKS = np.random.default_rng(0).integers(0, NL, len(DOCS)).tolist()
STATES = [(1, 1), (0, 1), (1, 0), (0, 0)]                             # (attention gate, MLP gate); first = intact
@torch.no_grad()
def run_doc(mod, d, gate):
    G_['gate'] = None if gate == (1, 1) else {'a': gate[0], 'm': gate[1]}
    x = d.view(1, -1).cuda(); pre, tail = x[:, :-LT], x[:, -LT:]
    o = fwd(mod, pre, use_cache=True); pkv = o.past_key_values; G_['on'] = True; G_['h'] = []
    for c in range(0, LT, 128): o = fwd(mod, tail[:, c:c + 128], past_key_values=pkv, use_cache=True); pkv = o.past_key_values
    G_['on'] = False; h = torch.cat(G_['h'], 0).half().cpu(); del o, pkv; return h
@torch.no_grad()
def states(arch):
    mod = ev.sample(arch); install(mod); H = {}
    for di, (d, l) in enumerate(zip(DOCS, BLOCKS)):
        G_['layer'] = l; G_['cap'] = {}
        H[(di, 'int')] = run_doc(mod, d, (1, 1))
        c = G_['cap']; G_['cap'] = None; G_['mean'] = {'a': c['a'] / c['a_n'], 'm': c['m'] / c['m_n']}
        for mode in ('zero', 'mean'):
            G_['mode'] = mode
            for g in STATES[1:]: H[(di, mode, g)] = run_doc(mod, d, g)
    G_['layer'] = -1
    return H, mod
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
TH, mod0 = states(json.loads(fp))
U = mod0.lm_head.weight.detach().float(); V_ = U.shape[0]; u1 = U.sum(0, keepdim=True); G = (U.T @ U - u1.T @ u1 / V_)   # d x d, = U^T P U
print(f'[branch] teacher states for {len(DOCS)} docs (blocks {BLOCKS}); hidden {tuple(TH[(0, "int")].shape)}', flush=True)
def q(X): return float((X @ G * X).sum(-1).mean()) / V_                 # mean over positions of |P U x|^2 / V
@torch.no_grad()
def scores(H):
    out = {k: [] for k in ('TR', 'D_zero', 'D_mean', 'cA_zero', 'cM_zero', 'cAM_zero', 'cA_mean', 'cM_mean', 'cAM_mean')}
    for di in range(len(DOCS)):
        E0 = (H[(di, 'int')].float() - TH[(di, 'int')].float()).cuda(); out['TR'].append(q(E0))
        for mode in ('zero', 'mean'):
            E = {(1, 1): E0}
            for g in STATES[1:]: E[g] = (H[(di, mode, g)].float() - TH[(di, mode, g)].float()).cuda()
            sa = {g: 2 * g[0] - 1 for g in STATES}; sm = {g: 2 * g[1] - 1 for g in STATES}
            cA = sum(sa[g] * E[g] for g in STATES) / 4; cM = sum(sm[g] * E[g] for g in STATES) / 4; cAM = sum(sa[g] * sm[g] * E[g] for g in STATES) / 4
            a_, m_, am_ = q(cA), q(cM), q(cAM)
            out[f'cA_{mode}'].append(a_); out[f'cM_{mode}'].append(m_); out[f'cAM_{mode}'].append(am_); out[f'D_{mode}'].append(a_ + m_ + am_)
    return {k: (float(np.mean(v)), v) for k, v in out.items()}
tags = ['fp16'] + [f'path={d}#{i}' for d, i, _ in json.load(open(a.rows_file))]
k_, n_ = map(int, a.part.split('/')); tags = tags[k_::n_]
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {json.loads(l)['tag'] for l in open(a.out)} if os.path.exists(a.out) else set()
with open(a.out, 'a') as fo:
    for tag in tags:
        if tag in done: continue
        t0 = time.time()
        if tag == 'fp16': H = TH
        else:
            d_, i_ = tag[5:].rsplit('#', 1); H, _ = states(json.loads(next(r for r in csv.DictReader(open(d_ + '/archs.csv')) if r['idx'] == i_)['arch_json']))
        sc = scores(H); row = dict(tag=tag, **{k: v[0] for k, v in sc.items()}, per_doc={k: v[1] for k, v in sc.items()}, blocks=BLOCKS, sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        print(f"[branch] {tag[-60:]}: TR {row['TR']:.4g} D_zero {row['D_zero']:.4g} D_mean {row['D_mean']:.4g} (cA {row['cA_zero']:.3g} cM {row['cM_zero']:.3g} cAM {row['cAM_zero']:.3g}) ({row['sec']} s)", flush=True)
print('[branch] done', flush=True)
