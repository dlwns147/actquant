"""E-0043 (rloop T20, E-B) stage 2: answer runs on synthetic key-to-value lookup items (e0043_common.gen_item), one arm per process.
Arms: <pair>:joint / <pair>:indep (frozen pairs.json members), sanity_v2 / sanity_v8 (known-answer pair), pool:<i> (smoke),
fp16 (no injection), fp16_aligned / fp16_orth (secondary arm: FP16 model, norm-matched error added to the gold value rows of every layer).
Decoding as tests/rloop/e0028_swap3.py: prefill prompt[:-1] into the arm's cache (quantized arms: the repository's KIVIFakeCache with
ThinK, Hadamard KV rotation, sink 8, residual 128, via LlamaEvaluator.sample), then greedy steps (<= 64 tokens, stop at newline/EOS).
Per item: exact_match (first-line UUID == gold), per-step gold-vs-rival logit margins m_i = logit(gold_i) - max_{t != gold_i} logit(t)
along the gold path while the greedy output still equals the gold prefix, gold_minus_rival_logit_margin = m at the first divergent
token (negative) or min_i m_i if the whole gold span is reproduced; quantized arms also: attended-token value-error readout
(relative V reconstruction error of the gold value rows in the prefill cache, per layer).
Secondary arm: per layer and KV group g, with W_h = o_proj columns of query head h, M_ind = sum_h W_h^T W_h and M_joint =
(sum_h W_h)^T (sum_h W_h); e = sqrt(E) u, u the top (aligned) or bottom (orthogonalised) generalized eigenvector of (M_joint, M_ind),
u^T M_ind u = 1, E = dv^T M_ind dv for the row's own deployed 2-bit group-128 rotated V quantization error dv. Both arms therefore have
the SAME independent-head energy sum_h ||W_h e||^2 = E and differ only in the joint energy ||sum_h W_h e||^2.
    python3 -u tests/rloop/e0043_judge.py --arm p5.155:joint --pairs DIR/pairs.json --split judge --start 0 --n 600 --out X.jsonl"""
import argparse, json, os, sys, time, hashlib
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0043_common as C
F = C.F
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--pairs', default='')
ap.add_argument('--split', default='judge', choices=['judge', 'calibration']); ap.add_argument('--start', type=int, default=0)
ap.add_argument('--n', type=int, default=1); ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
cfg = F.load_cfg()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(C.MP, use_fast=True)
torch.manual_seed(0)

def arm_arch(arm):
    if arm.startswith('pool:'): return C.build_pool(cfg)[int(arm.split(':')[1])]['arch']
    P = json.load(open(a.pairs))
    if arm.startswith('sanity_'): return P['sanity'][arm]
    pr, side = arm.split(':'); return P['pairs'][pr][f'{side}_arch']

VE = dict(on=False)
def load(arm):
    from model.kv_rotation import enable_kv_rotation, self_test
    self_test(); enable_kv_rotation(parts='kv')
    if arm.startswith('fp16'):
        from transformers import AutoModelForCausalLM
        mod = AutoModelForCausalLM.from_pretrained(C.MP, torch_dtype=torch.bfloat16, device_map={'': 0}); mod.eval()
        return mod, dict(memory_bytes=None, config_hash='fp16')
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.KIVICache import KIVIFakeCache
    from utils.func import process_dtype
    arch = arm_arch(arm); config = json.load(open('config/qwen3.json'))['Qwen3-8B']; acc = Accelerator()
    ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=C.MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                        datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                        k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=C.AWQ)
    mod = ev.sample(arch); mod.eval()
    orig = KIVIFakeCache._update_prefill
    def upd(self, key_states, value_states, layer_idx, cache_kwargs=None):          # attended-token value-error readout (gold value rows)
        out = orig(self, key_states, value_states, layer_idx, cache_kwargs=cache_kwargs)
        if VE['on'] and self.value_states_quant_cache[layer_idx] is not None:
            vq = self.value_states_quant_cache[layer_idx]; qe = vq.shape[2]; rows = [t for t in VE['val_tok'] if t < qe]
            if rows:
                r = torch.tensor(rows, device=vq.device); x = value_states[:, :, r].float(); y = vq[:, :, r].float()
                VE['err'][layer_idx] = float(((y - x) ** 2).sum() / (x ** 2).sum())
        return out
    KIVIFakeCache._update_prefill = upd
    return mod, dict(memory_bytes=F.memory(cfg, arch), config_hash=C.arch_hash(arch))

mod, meta = load(a.arm)
L = C.L; attn_mods = [mod.model.layers[l].self_attn for l in range(L)]

# ---------------- secondary arm: aligned vs orthogonalised norm-matched value error ----------------
INJ = dict(on=False)
if a.arm in ('fp16_aligned', 'fp16_orth'):
    import model.KIVICache as KC
    D = attn_mods[0].head_dim; NKV = mod.config.num_key_value_heads; REP = mod.config.num_attention_heads // NKV; DIRS = {}; LAM = {}
    for l, m in enumerate(attn_mods):
        W = m.o_proj.weight.float(); us, lams, Mi = [], [], []
        for g in range(NKV):
            Wh = [W[:, (g * REP + r) * D:(g * REP + r + 1) * D] for r in range(REP)]
            Mind = sum(w.T @ w for w in Wh); S = sum(Wh); Mjoint = S.T @ S
            Lc = torch.linalg.cholesky(Mind.double()); Li = torch.linalg.inv(Lc)
            ev_, Y = torch.linalg.eigh(Li @ Mjoint.double() @ Li.T)
            k = -1 if a.arm == 'fp16_aligned' else 0
            u = (Li.T @ Y[:, k]).float(); us.append(u); lams.append(float(ev_[k])); Mi.append(Mind)
        DIRS[l] = (torch.stack(us), torch.stack(Mi)); LAM[l] = lams
    def vhook(m, inp, out):
        if not INJ['on'] or out.shape[1] != INJ['T']: return out
        l = m._e43_layer; U, Mi = DIRS[l]; rows = torch.tensor(INJ['val_tok'], device=out.device)
        v = out[0, rows].view(len(rows), NKV, D).permute(1, 0, 2)[None]            # (1, NKV, n, D)
        dv = (KC.fake_quant(v.contiguous(), 128, 2, 'token') - v).float()[0]         # deployed 2-bit group-128 rotated error of each row
        E = torch.einsum('gni,gij,gnj->gn', dv, Mi, dv).clamp_min(0)                 # independent-head energy of the real error
        e = (E.sqrt()[..., None] * U[:, None, :]).permute(1, 0, 2).reshape(len(rows), NKV * D)
        out = out.clone(); out[0, rows] = (out[0, rows].float() + e).to(out.dtype); INJ['n'] += 1
        return out
    for l, m in enumerate(attn_mods): m.v_proj._e43_layer = l; m.v_proj.register_forward_hook(vhook)
    print(f'[e0043j] {a.arm}: joint/indep energy ratio of the injected direction, mean over layers/groups '
          f'{sum(sum(v) for v in LAM.values()) / (L * NKV):.3f}', flush=True)

@torch.no_grad()
def prefill(ids):
    x = torch.tensor([ids], device='cuda')
    try: pkv = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    except TypeError: pkv = mod(x[:, :-1], use_cache=True, num_logits_to_keep=1).past_key_values
    return pkv, x[:, -1:]

@torch.no_grad()
def decode(it):
    gold = it['gold_ids']; INJ.update(on=a.arm in ('fp16_aligned', 'fp16_orth'), T=it['n_tok'] - 1, val_tok=it['val_tok'], n=0)
    VE.update(on=True, val_tok=it['val_tok'], err={})
    pkv, t = prefill(it['ids']); INJ['on'] = False; VE['on'] = False
    gen, margins, div, first = [], [], None, None
    for i in range(C.MAXNEW):
        lg = mod(t, past_key_values=pkv, use_cache=True).logits[0, -1].float(); g = int(lg.argmax()); gen.append(g)
        if i == 0: first = [[int(j), float(v)] for v, j in zip(*lg.topk(5))]
        if div is None and i < len(gold):
            other = lg.clone(); other[gold[i]] = float('-inf'); mg = float(lg[gold[i]] - other.max()); margins.append(mg)
            if g != gold[i]: div = dict(pos=i, gen_tok=g, gold_tok=gold[i], margin=mg)
        if g == tok.eos_token_id or '\n' in tok.decode(gen) or g == tok.convert_tokens_to_ids('<|im_end|>'): break
        t = torch.tensor([[g]], device='cuda')
    del pkv
    if div is None and len(margins) < len(gold): div = dict(pos=len(margins), gen_tok=None, gold_tok=gold[len(margins)], margin=None, stopped=True)
    marg = div['margin'] if div is not None else min(margins)
    return tok.decode(gen), gen, margins, div, marg, first

done = set()
if os.path.exists(a.out):
    for l in open(a.out): done.add(json.loads(l)['item_id'])
t0 = time.time(); n = 0
with open(a.out, 'a') as fo:
    for j in range(a.start, a.start + a.n):
        it = C.gen_item(tok, a.split, j)
        if it['item_id'] in done: continue
        txt, gen, margins, div, marg, first = decode(it)
        p = C.parse(txt)
        rec = dict(arm=a.arm, split=a.split, item_id=it['item_id'], j=j, prompt_hash=it['prompt_hash'], n_tok=it['n_tok'], gold=it['gold'],
                   gold_index=it['gold_index'], n_records=it['n_records'], n_gold_tok=len(it['gold_ids']), pred_text=txt, gen_ids=gen, gen_tokens=len(gen),
                   exact_match=int(p == it['gold']), gold_minus_rival_logit_margin=marg, step_margins=margins, first_divergence=div, first_tok_top5=first,
                   value_err_gold_rows=[VE['err'].get(l) for l in range(L)] if VE['err'] else None,
                   value_err_gold_rows_mean=(sum(VE['err'].values()) / len(VE['err'])) if VE['err'] else None,
                   injected_layers=INJ.get('n') if a.arm in ('fp16_aligned', 'fp16_orth') else None,
                   memory_bytes=meta['memory_bytes'], config_hash=meta['config_hash'])
        fo.write(json.dumps(rec) + '\n'); fo.flush(); n += 1
        print(f'[e0043j] {a.arm} {it["item_id"]} em={rec["exact_match"]} margin={marg if marg is None else round(marg, 3)} tok={len(gen)} pred={txt[:50]!r} t={time.time() - t0:.0f}s', flush=True)
        torch.cuda.empty_cache()
print(f'[e0043j] {a.arm} done {n} rows in {time.time() - t0:.0f}s', flush=True)
