"""E-0085 engine: Qwen3-8B + project AWQ table + KIVI/ThinK KV (E-0062's evaluator settings), continuous batching.
Prefill: E-0062's own path, batch 1: ev.sample(arch) model + TF5KIVIFakeCache, whole prompt in one call (ThinK masks included).
Decode: own single-token forward over the model's modules; rows are stored from position 0 in preallocated K / V, so each row's
KIVI groups sit at its own multiples of 128. Cache rules = KIVIFakeCache.lazy_update: after a token's forward, K positions
[len-128, len) are fake-quantized when len % 128 == 0 (row's ThinK K mask applied before, sink 8 -> ceil(8/gs)*gs tokens FP), and
V position len-129 (ThinK V mask before and after, sink 8 FP). Same rotated fake_quant function object as the cache. fp16: none.
SDPA EFFICIENT backend with a length mask; the 4 query heads of one KV head are passed as 4 queries (repeat_kv without the copy).
Sampler: Qwen3-8B generation_config (T 0.6, top-k 20, top-p 0.95); one uniform per step from the item's own seed, inverse CDF in
token-id order (E-0064), so the stream is shared by the arms. Greedy when sample=False."""
import json, os, time
import numpy as np, torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
IM_END, EOT = 151645, 151643
R, SINK = 128, 8
CFG0 = '/SSD/actquant_rloop/work/rloop/experiments/'


def arch_of(arm, linears, n=36):
    if arm == 'knap5.155':
        return next(c['arch'] for c in json.load(open(CFG0 + 'E-0062/results/inputs/cfgs.json')) if c['name'] == 'knap7')
    if arm == 'grid5.155':
        return json.load(open(CFG0 + 'E-0023/results/prep/cfg_grid344.json'))[0]['arch']
    w, kv = {'fp16': (16, 16), 'w4kv4': (4, 4), 'w4kv3': (4, 3), 'w4kv2': (4, 2)}[arm]
    return dict(q=dict(w={l: [w] * n for l in linears}, k=[[kv, 128]] * n, v=[[kv, 128]] * n), p=dict(k=[0] * n, v=[0] * n))


def build_ev():
    from accelerate import Accelerator
    import evaluator as EV
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype, set_seed
    ini = EV.LlamaEvaluator.__init__
    def noload(self, *x, **kw):
        kw.update(datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={}); return ini(self, *x, **kw)
    EV.LlamaEvaluator.__init__ = noload
    m, pth = 'Qwen3-8B', '/SSD/huggingface/Qwen'; config = json.load(open('config/qwen3.json'))[m]
    self_test(); enable_kv_rotation(parts='kv'); set_seed(0)
    return EV.LlamaEvaluator(config, accelerator=Accelerator(), device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, n_sample=128,
                    seqlen=2048, min_seqlen=0, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=R, attn_sink=SINK,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy', last_tokens=None, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16'), config


class Engine:
    def __init__(s, model, fp=False):
        import model.KIVICache as KC, model.tf5.convert as CV
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        s.m, s.fp, s.KC, s.CV, s.rope = model, fp, KC, CV, apply_rotary_pos_emb
        s.kc = model.config.kivi_config; s.layers = model.model.layers; s.nl = len(s.layers)
        assert s.kc.residual_length == R and s.kc.sink == SINK and not s.kc.packing and s.kc.k_quant_scheme == 'channel'
        model.config.quant_kv_output = False
        if fp:
            s.kc.residual_length = 10 ** 9; s.kc.enable_think = False      # nothing is ever quantized or pruned
        assert s.KC.fake_quant.__name__ == '_rotated_fake_quant'

    def alloc(s, B, Tmax):
        s.B, s.Tmax = B, (Tmax + 15) // 16 * 16; z = lambda: torch.empty(B, 8, s.Tmax, 128, device='cuda', dtype=torch.bfloat16)
        s.K = [z() for _ in range(s.nl)]; s.V = [z() for _ in range(s.nl)]
        s.km = torch.ones(s.nl, B, 8, 128, device='cuda', dtype=torch.bfloat16); s.vm = s.km.clone()

    def free(s):
        s.K = s.V = s.km = s.vm = None; torch.cuda.empty_cache()

    @torch.no_grad()
    def prefill(s, ids, r):
        c = s.CV.make_kivi_cache(s.m.config); n = len(ids)
        lg = s.m(torch.tensor([ids], device='cuda'), cache=c, use_cache=True, logits_to_keep=1).logits[:, -1]
        cat = lambda a, b: a if b is None else (b if a is None else torch.cat([a, b], 2))
        for l in range(s.nl):
            k = cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l]); v = cat(c.value_states_quant_cache[l], c.value_states_full_cache[l])
            assert k.shape[2] == v.shape[2] == n
            s.K[l][r, :, :n] = k[0]; s.V[l][r, :, :n] = v[0]
            for M, x in ((s.km, c.key_keep_mask_cache[l]), (s.vm, c.value_keep_mask_cache[l])):
                M[l, r] = 1 if x is None else x[0].to(M.dtype)
        return lg[0].float()

    def move(s, src, dst, n):
        for l in range(s.nl):
            s.K[l][dst, :, :n] = s.K[l][src, :, :n]; s.V[l][dst, :, :n] = s.V[l][src, :, :n]
        s.km[:, dst] = s.km[:, src]; s.vm[:, dst] = s.vm[:, src]

    @torch.no_grad()
    def step(s, toks, lens):
        """toks, lens: python lists for rows 0..A-1; writes position lens[r], returns logits (A, V)."""
        A = len(toks); ar = torch.arange(A, device='cuda'); ln = torch.tensor(lens, device='cuda'); T = (max(lens) + 16) // 16 * 16
        x = s.m.model.embed_tokens(torch.tensor(toks, device='cuda')[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        mask = (torch.arange(T, device='cuda')[None] <= ln[:, None])[:, None, None]; new = [n + 1 for n in lens]
        vr = [i for i, n in enumerate(new) if n > R]; vi = torch.tensor(vr, device='cuda'); vp = torch.tensor([new[i] - R - 1 for i in vr], device='cuda')
        vsink = (vp < SINK)[:, None, None, None] if vr and min(new[i] - R - 1 for i in vr) < SINK else None; kr = [i for i, n in enumerate(new) if n % R == 0]
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            for l, lay in enumerate(s.layers):
                at = lay.self_attn; h = lay.input_layernorm(x)
                q = at.q_norm(at.q_proj(h).view(A, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(A, 1, 8, 128)).transpose(1, 2)
                v = at.v_proj(h).view(A, 1, 8, 128); q, k = s.rope(q, k, cos, sin); K, V = s.K[l], s.V[l]
                K[ar, :, ln] = k[:, :, 0]; V[ar, :, ln] = v[:, 0]
                o = F.scaled_dot_product_attention(q.reshape(A, 8, 4, 128), K[:A, :, :T], V[:A, :, :T], attn_mask=mask)
                x = x + at.o_proj(o.reshape(A, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
                if s.fp: continue
                for r in kr:
                    a, b = new[r] - R, new[r]; g = s.kc.k_group_size[l]; xk = K[r:r + 1, :, a:b] * s.km[l, r][None, :, None]
                    f = -(-SINK // g) * g if a == 0 else 0
                    if f < R: xk = torch.cat([xk[:, :, :f], s.KC.fake_quant(xk[:, :, f:].contiguous(), g, s.kc.k_bits[l], 'channel')], 2)
                    K[r:r + 1, :, a:b] = xk
                if vr:
                    vm = s.vm[l][vi][:, :, None]; xv = V[vi, :, vp][:, :, None] * vm
                    y = s.KC.fake_quant(xv.contiguous(), s.kc.v_group_size[l], s.kc.v_bits[l], 'token')
                    if vsink is not None: y = torch.where(vsink, xv, y)
                    V[vi, :, vp] = (y * vm)[:, :, 0]
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()

    @torch.no_grad()
    def choose(s, lg, us, greedy):
        tv, ti = lg.topk(20); lp = torch.log_softmax(lg, -1); ent = -(lp.exp() * lp).sum(-1)
        if greedy: j = ti[:, 0]
        else:
            p = torch.softmax(tv / 0.6, -1); p = torch.where(p.cumsum(-1) - p < 0.95, p, 0.); o = ti.argsort(-1); po, io = p.gather(1, o).double(), ti.gather(1, o)
            cs = po.cumsum(-1); u = torch.tensor(us, device='cuda', dtype=torch.float64)[:, None] * cs[:, -1:]
            j = io.gather(1, torch.searchsorted(cs, u, right=True).clamp_max(19))[:, 0]
        return torch.stack([j.double(), (tv[:, 0] - tv[:, 1]).double(), lp.gather(1, j[:, None])[:, 0].double(), ent.double()], 1).tolist()

    def run(s, items, cap, greedy, seed, on_done, stops=(IM_END, EOT), log=print):
        """items: dicts with ids (prompt token ids), idx (int, seeds the sampler). on_done(item, result)."""
        B = min(s.B, len(items)); q = list(items); act = []          # act[i] = state of row i, rows 0..len(act)-1 active
        t0 = time.time(); nstep = 0; ntok = 0
        def feed(st, lg_row):
            t, m, lp, e = lg_row; st['gen'].append(int(t)); st['mg'].append(round(m, 2)); st['lp'].append(round(lp, 3)); st['ent'].append(round(e, 3))
            return int(t) in stops or len(st['gen']) == cap
        def finish(st):
            g = st['gen']; on_done(st['it'], dict(gen_ids=g, stop=g[-1] if g[-1] in stops else None, hit_cap=g[-1] not in stops, n_tokens=len(g), prompt_len=st['n0'],
                    gold_first_lp=st['gl'], first_margin=st['mg'][0], margins=st['mg'], lps=st['lp'], ents=st['ent'], sec_prefill=st['tp'], sec_decode=time.time() - st['t'], step_end=nstep))
        while q or act:
            while q and len(act) < B:
                it = q.pop(0); t = time.time(); lg = s.prefill(it['ids'], len(act)); u = np.random.default_rng([seed, it['idx']]).random(cap)
                st = dict(it=it, gen=[], mg=[], lp=[], ent=[], n0=len(it['ids']), u=u, t=time.time(), tp=time.time() - t)
                st['gl'] = float(torch.log_softmax(lg, -1)[it['gold_first']]) if it.get('gold_first') is not None else None
                if feed(st, s.choose(lg[None], [u[0]], greedy)[0]): finish(st)
                else: act.append(st)
            if not act: continue
            lens = [st['n0'] + len(st['gen']) - 1 for st in act]
            lg = s.step([st['gen'][-1] for st in act], lens); nstep += 1; ntok += len(act)
            out = s.choose(lg, [st['u'][len(st['gen'])] for st in act], greedy)
            dead = [i for i, (st, o) in enumerate(zip(act, out)) if feed(st, o)]
            for i in sorted(dead, reverse=True):
                finish(act[i]); j = len(act) - 1
                if i != j:
                    s.move(j, i, act[j]['n0'] + len(act[j]['gen'])); act[i] = act[j]
                act.pop()
            if nstep % 500 == 0: log(f'[e87] step {nstep} active {len(act)} queue {len(q)} maxlen {max(lens)} tok {ntok} {ntok / (time.time() - t0):.0f} tok/s')
        log(f'[e87] endpoint: {nstep} steps {ntok} tokens {time.time() - t0:.0f}s')
