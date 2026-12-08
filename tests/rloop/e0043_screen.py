"""E-0043 (rloop T20, E-B) stage 1: independent-head vs joint-head VALUE screens, verification gate, frozen pairs, sanity pair.
FP16 Qwen3-8B (bf16), no benchmark data. For every layer l and every legal V option o = (bits, group, ThinK prune) of the stage-2
frame (tests/rloop/e0013_frame.py: 7 x 5 = 35), on calibration windows of 16,384 tokens (wikitext-2-raw-v1 train, two independent
draws of 16 disjoint windows, seed 43):
  prefix = first 15,872 tokens (cache), queries = last 512 positions (decode-like reads of the cache);
  dV = deployed V fake-quant error of the prefix cache (repository path: ThinK V keep-mask from the last 32 prefix queries,
       Hadamard-rotated token-scheme fake_quant, sink 8 kept FP, newest 128 prefix tokens FP; model/KIVICache.KIVIFakeCache._update_prefill)
  o_h  = A_h dV  (A_h = FP16 attention of query head h over the prefix, causal),  c_h = W_O^h o_h
  S_indep(l, o) = sum_g sum_{h in g} ||c_h||^2      S_joint(l, o) = sum_g ||sum_{h in g} c_h||^2      (g = the 8 KV groups of 4 query heads)
A config's screen value = sum over layers of its V option's table entry (exact for this FP16-attention screen).
Gate: on calibration lookup items (FP16, teacher-forced gold), per layer the attention mass of the answer-prefix queries on the gold
record vs its uniform share; a layer is READ if mean mass >= 10 x uniform share.
Pairs (frozen before any judge item): per cap, pool = 200 highest-memory distinct archive configs in [0.99 cap, cap]; candidate pairs
byte-matched within 0.1 % of the cap; the screens disagree (opposite member preferred) with the same call on both draws; ranked by the
smaller relative disagreement; the first pair whose differing-V layers include a READ layer is frozen.
    python3 -u tests/rloop/e0043_screen.py --out DIR [--n_doc 16] [--n_gate 20]"""
import argparse, json, os, sys, time, itertools, random
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0043_common as C
F = C.F
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n_doc', type=int, default=16)
ap.add_argument('--n_gate', type=int, default=20); ap.add_argument('--seq', type=int, default=16384); ap.add_argument('--tail', type=int, default=512)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t_start = time.time()
R, SINK, NOBS = 128, 8, 32
OPTS = [(b, g, p) for (b, g) in F.KV_BITS_GS for p in F.PRUNE]
cfg = F.load_cfg()

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from model.kv_rotation import enable_kv_rotation, self_test
import model.KIVICache as KC
self_test(); enable_kv_rotation(parts='kv')
tok = AutoTokenizer.from_pretrained(C.MP, use_fast=True)
mod = AutoModelForCausalLM.from_pretrained(C.MP, torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa'); mod.eval()
attn_mods = [mod.model.layers[l].self_attn for l in range(C.L)]
D = attn_mods[0].head_dim; NH = mod.config.num_attention_heads; NKV = mod.config.num_key_value_heads; REP = NH // NKV
GRAM = {}
for l, m in enumerate(attn_mods):                                    # per layer, per KV group: W_g^T W_g (4D x 4D), W_g = o_proj columns of the group's heads
    W = m.o_proj.weight.float()                                     # (hidden, NH*D)
    GRAM[l] = torch.stack([W[:, g * REP * D:(g + 1) * REP * D].T @ W[:, g * REP * D:(g + 1) * REP * D] for g in range(NKV)])  # (NKV, 4D, 4D)

# ---------------- calibration windows (public corpus, not benchmark data) ----------------
from datasets import load_dataset
src = 'wikitext-2-raw-v1/train'
txt = '\n\n'.join(x['text'] for x in load_dataset('wikitext', 'wikitext-2-raw-v1', split='train'))
allids = tok(txt, add_special_tokens=False)['input_ids']
nwin = len(allids) // a.seq; order = list(range(nwin)); random.Random(43).shuffle(order)
assert nwin >= 2 * a.n_doc, nwin
DRAWS = [[order[i] for i in range(d * a.n_doc, (d + 1) * a.n_doc)] for d in range(2)]
json.dump(dict(source=src, n_tokens=len(allids), seq=a.seq, n_windows=nwin, seed=43, draws=DRAWS), open(os.path.join(a.out, 'calib_docs.json'), 'w'))
print(f'[e0043s] corpus {src}: {len(allids)} tokens, {nwin} windows; draws {DRAWS}', flush=True)

# ---------------- hooks ----------------
ST = dict(mode=None)
def qkv(m, h, pe):
    T = h.shape[1]; cos, sin = pe
    q = m.q_norm(m.q_proj(h).view(1, T, -1, D)).transpose(1, 2); k = m.k_norm(m.k_proj(h).view(1, T, -1, D)).transpose(1, 2)
    v = m.v_proj(h).view(1, T, -1, D).transpose(1, 2); q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v

def screen_layer(l, m, q, k, v):
    T = q.shape[2]; T0 = T - a.tail; QE = T0 - R
    qv = q[:, :, T0:].float(); kk = k.float().repeat_interleave(REP, 1)
    s = (qv @ kk.transpose(-1, -2)) * m.scaling                     # (1, NH, tail, T)
    causal = torch.arange(T, device=q.device)[None, :] > torch.arange(T0, T, device=q.device)[:, None]
    A = s.masked_fill(causal, float('-inf')).softmax(-1)[..., :QE]; del s
    vold = v[:, :, :QE].contiguous(); res = np.zeros((len(OPTS), 2))
    masks = {}
    for p in sorted({o[2] for o in OPTS}):
        if p > 0: _, km = KC._think_value_pruner_attention_driven(vold, q[:, :, :T0], k[:, :, :QE], pruning_dim=p); masks[p] = km.unsqueeze(2).to(v.dtype)
        else: masks[p] = None
    G = GRAM[l]
    for i, (b, g, p) in enumerate(OPTS):
        x = vold if masks[p] is None else vold * masks[p]
        xq = KC.fake_quant(x, g, b, 'token'); xq = KC.KIVIFakeCache._restore_sink(xq, x, SINK)
        if masks[p] is not None: xq = xq * masks[p]
        dV = (xq.float() - vold.float()).repeat_interleave(REP, 1)  # (1, NH, QE, D)
        O = (A @ dV)[0]                                              # (NH, tail, D)
        Og = O.view(NKV, REP, a.tail, D).permute(0, 2, 1, 3).reshape(NKV, a.tail, REP * D)   # (NKV, tail, 4D)
        joint = torch.einsum('gti,gij,gtj->', Og, G, Og).item()
        Gd = G.view(NKV, REP, D, REP, D); Oh = O.view(NKV, REP, a.tail, D)
        indep = torch.einsum('grti,grij,grtj->', Oh, torch.stack([Gd[:, r, :, r, :] for r in range(REP)], 1), Oh).item()
        res[i] = (indep, joint)
    ST['tab'][l] += res

def gate_layer(l, m, q, k, v):
    it = ST['item']; P0 = it['n_tok'] - 1; ng = len(it['gold_ids']); T = q.shape[2]
    qq = q[:, :, P0:P0 + ng].float(); kk = k.float().repeat_interleave(REP, 1)
    s = (qq @ kk.transpose(-1, -2)) * m.scaling
    causal = torch.arange(T, device=q.device)[None, :] > torch.arange(P0, P0 + ng, device=q.device)[:, None]
    A = s.masked_fill(causal, float('-inf')).softmax(-1)
    rec = torch.tensor(it['rec_tok'], device=q.device)
    ST['gate'][l] = (A[..., rec].sum(-1).mean().item(), A[..., rec].sum(-1).mean((0, 2)).cpu().tolist())

def pre_hook(m, args, kwargs):
    if ST['mode'] is None: return
    h = kwargs.get('hidden_states', args[0] if args else None); pe = kwargs.get('position_embeddings', args[1] if len(args) > 1 else None)
    l = m.layer_idx
    with torch.no_grad():
        q, k, v = qkv(m, h, pe)
        (screen_layer if ST['mode'] == 'screen' else gate_layer)(l, m, q, k, v)
for m in attn_mods: m.register_forward_pre_hook(pre_hook, with_kwargs=True)

# ---------------- screens ----------------
TAB = np.zeros((2, C.L, len(OPTS), 2))
for d in range(2):
    for wi, w in enumerate(DRAWS[d]):
        ST.update(mode='screen', tab=TAB[d]); t0 = time.time()
        with torch.no_grad(): mod(torch.tensor([allids[w * a.seq:(w + 1) * a.seq]], device='cuda'), use_cache=False, logits_to_keep=1)
        ST['mode'] = None; torch.cuda.empty_cache()
        print(f'[e0043s] draw {d} doc {wi} window {w}: {time.time() - t0:.1f}s; layer0 2-bit/4-bit indep {TAB[d, 0, OPTS.index((2, 128, 0)), 0]:.4g}/{TAB[d, 0, OPTS.index((4, 128, 0)), 0]:.4g}', flush=True)
np.savez(os.path.join(a.out, 'tables.npz'), tab=TAB, opts=np.array(OPTS))
json.dump(dict(opts=OPTS, axes='draw, layer, option, (S_indep, S_joint)', n_doc=a.n_doc, tail=a.tail), open(os.path.join(a.out, 'tables_meta.json'), 'w'))
# known-answer checks of the screen: more bits -> less error; joint <= REP * indep (Cauchy-Schwarz) and joint >= 0
mono = all(TAB[d, l, OPTS.index((2, 128, 0)), 0] > TAB[d, l, OPTS.index((3, 128, 0)), 0] > TAB[d, l, OPTS.index((4, 128, 0)), 0] for d in range(2) for l in range(C.L))
cs = bool(np.all(TAB[..., 1] <= REP * TAB[..., 0] * (1 + 1e-4)) and np.all(TAB[..., 1] >= 0))
print(f'[e0043s] screen checks: monotone in bits {mono}; 0 <= joint <= 4 indep {cs}', flush=True)

# ---------------- gate (FP16, calibration lookup items) ----------------
GATE = []
for j in range(a.n_gate):
    it = C.gen_item(tok, 'calibration', j); ST.update(mode='gate', item=it, gate={})
    with torch.no_grad(): mod(torch.tensor([it['ids'] + it['gold_ids'][:-1]], device='cuda'), use_cache=False, logits_to_keep=1)
    ST['mode'] = None; torch.cuda.empty_cache()
    GATE.append(dict(item_id=it['item_id'], prompt_hash=it['prompt_hash'], n_tok=it['n_tok'], n_rec=len(it['rec_tok']),
                     uniform=len(it['rec_tok']) / it['n_tok'], mass=[ST['gate'][l][0] for l in range(C.L)], mass_per_head=[ST['gate'][l][1] for l in range(C.L)]))
    print(f'[e0043s] gate {it["item_id"]}: max-layer mass {max(GATE[-1]["mass"]):.3f} at layer {int(np.argmax(GATE[-1]["mass"]))}, uniform {GATE[-1]["uniform"]:.5f}', flush=True)
mass = np.mean([g['mass'] for g in GATE], 0); uni = float(np.mean([g['uniform'] for g in GATE]))
READ = [l for l in range(C.L) if mass[l] >= 10 * uni]
json.dump(dict(items=GATE, mean_mass=mass.tolist(), mean_uniform=uni, read_rule='mean mass >= 10 x uniform share', read_layers=READ),
          open(os.path.join(a.out, 'gate.json'), 'w'))
print(f'[e0043s] read layers ({len(READ)}): {READ}', flush=True)

# ---------------- pool scores, pairs, freeze ----------------
pool = C.build_pool(cfg)
def opt_idx(arch, l): return OPTS.index((int(arch['q']['v'][l][0]), int(arch['q']['v'][l][1]), int(arch['p']['v'][l])))
for r in pool:
    ix = [opt_idx(r['arch'], l) for l in range(C.L)]
    r['S_indep'] = [float(sum(TAB[d, l, ix[l], 0] for l in range(C.L))) for d in range(2)]
    r['S_joint'] = [float(sum(TAB[d, l, ix[l], 1] for l in range(C.L))) for d in range(2)]
with open(os.path.join(a.out, 'pool_scores.jsonl'), 'w') as f:
    for i, r in enumerate(pool): f.write(json.dumps(dict(pool_idx=i, **{k: v for k, v in r.items()})) + '\n')
PAIRS = {}; CANDS = {}
for cap in C.CAPS:
    P = [(i, r) for i, r in enumerate(pool) if r['cap'] == cap]; tol = 0.001 * F.budget_bytes(cap); cands = []
    mi = np.mean([r['S_indep'] for _, r in P], 0); mj = np.mean([r['S_joint'] for _, r in P], 0)
    for (i, x), (j, y) in itertools.combinations(P, 2):
        if abs(x['memory_bytes'] - y['memory_bytes']) > tol: continue
        di = [x['S_indep'][d] - y['S_indep'][d] for d in range(2)]; dj = [x['S_joint'][d] - y['S_joint'][d] for d in range(2)]
        if not (all(z > 0 for z in di) or all(z < 0 for z in di)): continue        # independent screen keeps its call on both draws
        if not (all(z > 0 for z in dj) or all(z < 0 for z in dj)): continue        # joint screen keeps its call on both draws
        if (di[0] > 0) == (dj[0] > 0): continue                                    # screens agree -> not a disagreement pair
        strength = min(min(abs(di[d]) / mi[d], abs(dj[d]) / mj[d]) for d in range(2))
        vdiff = [l for l in range(C.L) if opt_idx(x['arch'], l) != opt_idx(y['arch'], l)]
        cands.append(dict(a=i, b=j, strength=strength, vdiff_layers=vdiff, read_overlap=sorted(set(vdiff) & set(READ)), mem_diff_bytes=x['memory_bytes'] - y['memory_bytes']))
    cands.sort(key=lambda c: -c['strength']); CANDS[str(cap)] = dict(n_byte_matched_disagree=len(cands), top=cands[:50])
    for c in cands:
        if c['read_overlap']:
            x, y = pool[c['a']], pool[c['b']]
            jm, im = (c['a'], c['b']) if x['S_joint'][0] < y['S_joint'][0] else (c['b'], c['a'])
            PAIRS[f'p{cap}'] = dict(cap=cap, joint_choice=jm, indep_choice=im, joint_arch=pool[jm]['arch'], indep_arch=pool[im]['arch'],
                                   joint_hash=pool[jm]['config_hash'], indep_hash=pool[im]['config_hash'],
                                   memory_bytes=dict(joint=pool[jm]['memory_bytes'], indep=pool[im]['memory_bytes']),
                                   S_indep=dict(joint=pool[jm]['S_indep'], indep=pool[im]['S_indep']), S_joint=dict(joint=pool[jm]['S_joint'], indep=pool[im]['S_joint']), **c)
            break
    print(f'[e0043s] cap {cap}: {len(P)} pool configs, {len(cands)} byte-matched disagreeing pairs; frozen: {PAIRS.get(f"p{cap}", {}).get("a")}/{PAIRS.get(f"p{cap}", {}).get("b")}', flush=True)
json.dump(CANDS, open(os.path.join(a.out, 'pair_candidates.json'), 'w'))
# sanity pair: highest-memory 5.155 pool config, READ layers' V set to 2 bits vs 8 bits (group 128, no V pruning)
base = pool[0]['arch']; SAN = {}
for nb in (2, 8):
    s = json.loads(json.dumps(base))
    for l in READ: s['q']['v'][l] = [nb, 128]; s['p']['v'][l] = 0
    SAN[f'sanity_v{nb}'] = s
json.dump(dict(pairs=PAIRS, sanity=SAN, read_layers=READ, frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S'), screen_checks=dict(monotone=mono, cauchy_schwarz=cs)),
          open(os.path.join(a.out, 'pairs.json'), 'w'), indent=1)
print(f'[e0043s] frozen {len(PAIRS)} pairs -> {a.out}/pairs.json; total {time.time() - t_start:.0f}s', flush=True)
