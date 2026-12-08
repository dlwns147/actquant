"""CACHE-AVERAGING PREMISE (PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (41); rule fixed 10-31 before any value).
Theory (item (38)): at a decode step, head h's output o = sum_j a_j v_j. A per-token cache error eps_j (random direction, |eps_j| =
s |v_j|, independent across tokens) moves it by |sum_j a_j eps_j| ~ s sqrt(sum_j a_j^2 |v_j|^2); a weight error on W_v (one map E on
every token, |E| = s) moves it by |E o| ~ s |o|. Their ratio per unit relative error,
    rho_h = sqrt(sum_{j in Q} a_j^2 |v_j|^2) / |o|,   Q = the quantized positions (after the 8 sink tokens, before the 128-token
    full-precision residual window),
is the price of V-cache precision relative to W_v precision at that head. Prediction: for heads whose attention spreads as the context
grows, rho falls with L (~ L^-1/2 for uniform attention); for retrieval heads (attention on the needle) rho stays near its 4K value.
Measured on the FP16 / bf16 model (no quantization): RULER prompts (niah_single_2, niah_multikey_3, ruler_vt, ruler_cwe; seed 0),
prefill with SDPA, then 8 greedy decode steps with eager attention; per layer / head: rho and n_eff = 1 / sum_j a_j^2 at every step.
    python tests/cache_avg.py <model> <lengths a,b,..> <n per task> [tasks]   (sbatch/actquant/awq_table.sh script mode)
    -> save/cache_avg/<model>.json"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.ruler_utils import niah_utils, vt_utils, cwe_utils
from utils.func import set_seed

TAG_ = next((a[4:] for a in sys.argv if a.startswith('tag=')), ''); YARN_ = float(next((a[5:] for a in sys.argv if a.startswith('yarn=')), 0))   # item (54)
sys.argv = [a for a in sys.argv if not a.startswith(('tag=', 'yarn='))]
m, LS, n = sys.argv[1], [int(v) for v in sys.argv[2].split(',')], int(sys.argv[3])
tasks = sys.argv[4].split(',') if len(sys.argv) > 4 else ['niah_single_2', 'niah_multikey_3', 'ruler_vt', 'ruler_cwe']
SINK, RES, G = 8, 128, 8
path = {'Llama': '/SSD/huggingface/meta-llama', 'Qwen2': '/SSD/huggingface/Qwen'}[m.split('-')[0].split('.')[0]] + '/' + m
tok = AutoTokenizer.from_pretrained(path)
import utils.func as _uf; _uf.ROPE_YARN = YARN_
from transformers import AutoConfig
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                             **({'rope_scaling': _uf.rope_override(AutoConfig.from_pretrained(path).max_position_embeddings)} if YARN_ else {})).cuda().eval()
print('rope_scaling', getattr(model.config, 'rope_scaling', None), flush=True)
NL, NH, NKV = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.num_key_value_heads; GRP = NH // NKV
_e = model.generation_config.eos_token_id; EOS = set(_e if isinstance(_e, (list, tuple)) else [_e]) | {tok.eos_token_id}
GEN = {'ruler_vt': vt_utils.get_vt_dataset, 'ruler_cwe': cwe_utils.get_cw_dataset}


def set_attn(impl):
    if hasattr(model, 'set_attn_implementation'):
        try: model.set_attn_implementation(impl); return
        except Exception: pass
    model.config._attn_implementation = impl
    for mod in model.modules():
        if hasattr(mod, 'config') and hasattr(mod.config, '_attn_implementation'): mod.config._attn_implementation = impl


out = f'save/cache_avg/{m}{("_" + TAG_) if TAG_ else ""}.json'; os.makedirs(os.path.dirname(out), exist_ok=True)
OUT = json.load(open(out)) if os.path.exists(out) else dict(model=m, sink=SINK, residual=RES, steps=G, cells={})
for L in LS:
    for task in tasks:
        cell = f'{task} {L}'
        if cell in OUT['cells']: continue
        set_seed(0)
        f = GEN.get(task) or getattr(niah_utils, task)
        try:
            ds = f(model=path, max_seq_lengths=[L], num_samples=n)['test']
            RHO, NEF = [], []
            for d in ds:
                prompt = tok.apply_chat_template([{'role': 'user', 'content': d['input']}], tokenize=False, add_generation_prompt=True) + d.get('gen_prefix', '')
                x = torch.tensor([tok(prompt, add_special_tokens=False)['input_ids']], device='cuda'); t0 = time.time()
                set_attn('sdpa')
                with torch.inference_mode():
                    pkv = model.model(input_ids=x[:, :-1], use_cache=True).past_key_values
                    set_attn('eager'); cur = x[:, -1:]; rs, ns = [], []
                    for step in range(G):
                        o = model(input_ids=cur, past_key_values=pkv, use_cache=True, output_attentions=True); pkv = o.past_key_values
                        r_l, n_l = [], []
                        for li in range(NL):
                            a = o.attentions[li][0, :, 0, :].float()                         # (heads, T)
                            V = (pkv.value_cache[li] if hasattr(pkv, 'value_cache') else pkv[li][1])[0].float()   # (kv heads, T, d)
                            V = V.repeat_interleave(GRP, 0)                                   # (heads, T, d)
                            T_ = a.shape[1]; q = torch.zeros(T_, device=a.device); q[SINK:max(SINK, T_ - RES)] = 1
                            vn2 = (V ** 2).sum(-1)                                            # (heads, T)
                            num = ((a ** 2) * vn2 * q).sum(-1).sqrt(); oo = torch.einsum('ht,htd->hd', a, V).norm(dim=-1)
                            r_l.append((num / oo.clamp_min(1e-12)).cpu().numpy()); n_l.append((1 / (a ** 2).sum(-1)).cpu().numpy())
                        rs.append(np.stack(r_l)); ns.append(np.stack(n_l))
                        nxt = int(o.logits[0, -1].argmax())
                        if nxt in EOS: break
                        cur = torch.tensor([[nxt]], device='cuda')
                RHO.append(np.mean(rs, 0)); NEF.append(np.mean(ns, 0))
                print(cell, d.get('index', len(RHO)), f'rho median {np.median(RHO[-1]):.4f} n_eff median {np.median(NEF[-1]):.1f} {time.time() - t0:.1f}s', flush=True)
                del pkv; torch.cuda.empty_cache()
            OUT['cells'][cell] = dict(rho=np.array(RHO).round(5).tolist(), n_eff=np.array(NEF).round(2).tolist())   # (samples, layers, heads)
        except torch.cuda.OutOfMemoryError:
            print(cell, 'OOM -- skipped', flush=True); torch.cuda.empty_cache(); continue
        json.dump(OUT, open(out, 'w'))
