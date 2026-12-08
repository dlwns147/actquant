"""K-PATH LENGTH PRICE (PROJECT.md section 6 'KNAPSACK NOT DOMINATED' item (51); rule fixed 10-31 before any value).
Why: item (50) decided K VISIBLE -- the K-cache quantization error is 6.6 % (Llama) / 4.9 % (Qwen) of the stage-2 4K objective (V
2 %), so the K path is where a length price could be carried into the 4K objective. Its premise, as rho was for V in item (41): how
does the attention-output error from a per-token key error, relative to the error from a systematic key map, change with L?
Exact (not first order), per decode step / layer / head, on the FP16 / bf16 model: logits z_j = q . k_j / sqrt(d) (q from the q_proj
hook + RoPE at the step's position, k_j the post-RoPE cached keys; checked against the eager attention weights), o = softmax(z) V.
  cache error: k_j -> k_j + s |k_j| u_j for the quantized positions Q (after the 8 sink tokens, before the 128-token residual window),
               u_j independent uniform directions -> z'_j = z_j + s |k_j| |q| xi_j / d, xi_j ~ N(0, 1);
  systematic:  k_j -> k_j + E k_j for EVERY position, E = s G / sqrt(d), G i.i.d. N(0, 1) (one draw per step), the form of a weight
               error on the key map;
  e = |softmax(z') V - o| / |o|, averaged over 4 draws; rho^K_h = e_cache / e_sys, at s = 0.1 and 0.3.
The exact softmax keeps the rank flips among many distractors (the extreme-value effect that a first-order expansion drops), so rho^K
can RISE with L at sharp retrieval heads and fall at diffuse heads -- the measurement decides which dominates per layer.
    python tests/kcache_avg.py <model> <lengths a,b,..> <n per task> [tasks]   (sbatch/actquant/awq_table.sh script mode)
    -> save/cache_avg/<model>_Kv2.json"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.ruler_utils import niah_utils, vt_utils, cwe_utils
from utils.func import set_seed

TAG_ = next((a[4:] for a in sys.argv if a.startswith('tag=')), 'Kv2'); YARN_ = float(next((a[5:] for a in sys.argv if a.startswith('yarn=')), 0))   # docker exec drops host env; yarn= item (54)
sys.argv = [a for a in sys.argv if not a.startswith(('tag=', 'yarn='))]
m, LS, n = sys.argv[1], [int(v) for v in sys.argv[2].split(',')], int(sys.argv[3])
tasks = sys.argv[4].split(',') if len(sys.argv) > 4 else ['niah_single_2', 'niah_multikey_3', 'ruler_vt', 'ruler_cwe']
SINK, RES, G, SS, DRAWS = 8, 128, 8, (0.1, 0.3), 4
path = {'Llama': '/SSD/huggingface/meta-llama', 'Qwen2': '/SSD/huggingface/Qwen'}[m.split('-')[0].split('.')[0]] + '/' + m
tok = AutoTokenizer.from_pretrained(path)
import utils.func as _uf; _uf.ROPE_YARN = YARN_
from transformers import AutoConfig
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                             **({'rope_scaling': _uf.rope_override(AutoConfig.from_pretrained(path).max_position_embeddings)} if YARN_ else {})).cuda().eval()
print('rope_scaling', getattr(model.config, 'rope_scaling', None), flush=True)
cfg = model.config; NL, NH, NKV = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads; GRP = NH // NKV; HD = cfg.hidden_size // NH
_e = model.generation_config.eos_token_id; EOS = set(_e if isinstance(_e, (list, tuple)) else [_e]) | {tok.eos_token_id}
GEN = {'ruler_vt': vt_utils.get_vt_dataset, 'ruler_cwe': cwe_utils.get_cw_dataset}
mod = sys.modules[type(model.model.layers[0].self_attn).__module__]; rope = getattr(model.model, 'rotary_emb', None)
QH = {}
for li, lay in enumerate(model.model.layers):
    lay.self_attn.q_proj.register_forward_hook(lambda mo, i, o, li=li: QH.__setitem__(li, o.detach()) if o.shape[1] == 1 else None)   # decode only (18:05: the prefill q of 32 layers OOM'd Llama 16K)


def set_attn(impl):
    if hasattr(model, 'set_attn_implementation'):
        try: model.set_attn_implementation(impl); return
        except Exception: pass
    model.config._attn_implementation = impl
    for mo in model.modules():
        if hasattr(mo, 'config') and hasattr(mo.config, '_attn_implementation'): mo.config._attn_implementation = impl


out = f'save/cache_avg/{m}_{TAG_}.json'; os.makedirs(os.path.dirname(out), exist_ok=True)   # 17:56: per-KV-head code (the _K.json run OOM'd at Llama 16K); both models rerun; tag=Kv3 (item (53)) also stores the absolute errors
OUT = json.load(open(out)) if os.path.exists(out) else dict(model=m, sink=SINK, residual=RES, steps=G, s=list(SS), draws=DRAWS, cells={})
gen = torch.Generator(device='cuda').manual_seed(0)
for L in LS:
    for task in tasks:
        cell = f'{task} {L}'
        if cell in OUT['cells']: continue
        set_seed(0); f = GEN.get(task) or getattr(niah_utils, task)
        try:
            ds = f(model=path, max_seq_lengths=[L], num_samples=n)['test']; RHO = {s: [] for s in SS}; CHK = []; ES = {s: [] for s in SS}; EC = {s: [] for s in SS}
            for d in ds:
                prompt = tok.apply_chat_template([{'role': 'user', 'content': d['input']}], tokenize=False, add_generation_prompt=True) + d.get('gen_prefix', '')
                x = torch.tensor([tok(prompt, add_special_tokens=False)['input_ids']], device='cuda'); t0 = time.time()
                set_attn('sdpa')
                with torch.inference_mode():
                    pkv = model.model(input_ids=x[:, :-1], use_cache=True).past_key_values
                    set_attn('eager'); cur = x[:, -1:]; rs = {s: [] for s in SS}; pos = x.shape[1] - 1; es_ = {s: [] for s in SS}; ec_ = {s: [] for s in SS}
                    for step in range(G):
                        o = model(input_ids=cur, past_key_values=pkv, use_cache=True, output_attentions=True); pkv = o.past_key_values
                        pid = torch.tensor([[pos + step]], device='cuda')
                        r_s = {s: [] for s in SS}; e_s = {s: [] for s in SS}; c_s = {s: [] for s in SS}
                        for li in range(NL):
                            q = QH[li].view(1, 1, NH, HD).transpose(1, 2)                                   # (1, H, 1, d) pre-RoPE
                            cos, sin = (rope(q, pid) if rope is not None else model.model.layers[li].self_attn.rotary_emb(q, pid))
                            q, _ = mod.apply_rotary_pos_emb(q, q, cos, sin); q = q[0, :, 0].float()          # (H, d)
                            Kc = (pkv.key_cache[li] if hasattr(pkv, 'key_cache') else pkv[li][0])[0]              # (kv heads, T, d) bf16
                            Vc = (pkv.value_cache[li] if hasattr(pkv, 'value_cache') else pkv[li][1])[0]
                            T_ = Kc.shape[1]; Qm = torch.zeros(T_, device=Kc.device); Qm[SINK:max(SINK, T_ - RES)] = 1
                            acc = {s: [] for s in SS}; chk = []; aes = {s: [] for s in SS}; aec = {s: [] for s in SS}
                            for g in range(NKV):                                                           # 17:56: per KV head (Llama 16K OOM'd on A5000)
                                K, V, qg = Kc[g].float(), Vc[g].float(), q[g * GRP:(g + 1) * GRP]           # (T, d), (T, d), (GRP, d)
                                z = qg @ K.T / HD ** 0.5; a = torch.softmax(z, -1); o0 = a @ V
                                if li == 0 and step == 0: chk.append(float((a - o.attentions[li][0, g * GRP:(g + 1) * GRP, 0, :].float()).abs().max()))
                                kn, qn = K.norm(dim=-1), qg.norm(dim=-1)
                                for s in SS:
                                    ec = es = 0.0
                                    for _ in range(DRAWS):
                                        xi = torch.randn(z.shape, device=z.device, generator=gen)
                                        zc = z + s * kn[None] * qn[:, None] * xi * Qm / HD
                                        Gm = torch.randn(HD, HD, device=z.device, generator=gen) * s / HD ** 0.5
                                        zs = z + (qg @ Gm) @ K.T / HD ** 0.5                                 # q . (G k) = (q G) . k
                                        ec = ec + (torch.softmax(zc, -1) @ V - o0).norm(dim=-1)
                                        es = es + (torch.softmax(zs, -1) @ V - o0).norm(dim=-1)
                                    acc[s].append((ec / es.clamp_min(1e-12)).cpu().numpy())
                                    on = o0.norm(dim=-1).clamp_min(1e-12); aes[s].append((es / DRAWS / on).cpu().numpy()); aec[s].append((ec / DRAWS / on).cpu().numpy())
                            if chk: CHK.append(max(chk))
                            for s in SS: r_s[s].append(np.concatenate(acc[s])); e_s[s].append(np.concatenate(aes[s])); c_s[s].append(np.concatenate(aec[s]))
                        for s in SS: rs[s].append(np.stack(r_s[s])); es_[s].append(np.stack(e_s[s])); ec_[s].append(np.stack(c_s[s]))
                        nxt = int(o.logits[0, -1].argmax())
                        if nxt in EOS: break
                        cur = torch.tensor([[nxt]], device='cuda')
                for s in SS: RHO[s].append(np.mean(rs[s], 0)); ES[s].append(np.mean(es_[s], 0)); EC[s].append(np.mean(ec_[s], 0))
                print(cell, d.get('index', len(RHO[SS[0]])), ' '.join(f'rhoK(s={s}) median {np.median(RHO[s][-1]):.3f}' for s in SS), f'| softmax check {CHK[-1]:.1e} | {time.time() - t0:.1f}s', flush=True)
                del pkv; torch.cuda.empty_cache()
            OUT['cells'][cell] = {f'rho_s{s}': np.array(RHO[s]).round(5).tolist() for s in SS}; OUT['cells'][cell]['check'] = max(CHK)
            for s in SS: OUT['cells'][cell][f'esys_s{s}'] = np.array(ES[s]).astype(float).tolist(); OUT['cells'][cell][f'ecache_s{s}'] = np.array(EC[s]).astype(float).tolist()
        except torch.cuda.OutOfMemoryError:
            print(cell, 'OOM -- skipped', flush=True); torch.cuda.empty_cache(); continue
        json.dump(OUT, open(out, 'w'))
