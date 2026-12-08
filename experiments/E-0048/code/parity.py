"""E-0048 parity run: packed decode (arm new = E-0048 kernels + PackedKIVICache; arm old = the pre-E-0048 packed path)
against fake-quant decode (arm fake), per model x configuration x prompt.

Per prompt: prefill (logits_to_keep=1), fake greedy 64 steps (reference tokens), then each packed arm teacher-forced on the
fake tokens. Greedy 64-token outputs of an arm are identical to fake's iff its top-1 equals fake's token at all 64 steps
(same prefix at every step), so 'identical' is read from the teacher-forced run.
Recorded per step and arm: top-1 of both paths, log p of fake's top-1 under both, max |delta logit| over the vocabulary,
fake's top1-top2 margin, non-finite flags, and (arm new) the max |attention logit| per layer; per run tokens/s, peak memory.
  python3 -u parity.py --model qwen3 --configs b2_g128_s0_t0,... --arms fake,new[,old] --out <dir> [--n 8] [--lengths 2048,16384]
"""
import argparse, gc, json, os, sys, time, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=list(C.MODELS))
ap.add_argument('--configs', default=','.join(C.CONFIGS))
ap.add_argument('--arms', default='fake,fake32,new,old')
ap.add_argument('--old-configs', default='b2_g32_s0_t0,b2_g128_s0_t0,b4_g32_s0_t0,b4_g128_s0_t0')
ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--units', default=None, help='comma list of unit ids (smoke)')
ap.add_argument('--lengths', default='2048,16384')
ap.add_argument('--steps', type=int, default=64)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device('cuda:0')
M, tok, mpath = C.load(a.model)
C.convert(M, tok, a.model)
info = C.env_info(M); info.update(model=a.model, path=mpath, args=vars(a))
print('[parity] ' + json.dumps(info), flush=True)
json.dump(info, open(os.path.join(a.out, f'info_{a.model}.json'), 'w'), indent=1)
P = C.prompts(tok, a.model, [int(x) for x in a.lengths.split(',')], a.n, os.path.join(C.EXP, 'results', 'inputs'))
if a.units:
    keep = set(a.units.split(','))
    P = [p for p in P if p['unit'] in keep]
OUT = open(os.path.join(a.out, f'steps_{a.model}.jsonl'), 'a')
DONE = set()
for ln in open(os.path.join(a.out, f'steps_{a.model}.jsonl')):
    try:
        r = json.loads(ln); DONE.add((r['config'], r['unit'], r['arm']))
    except Exception:  # noqa: BLE001
        pass


from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface  # noqa: E402
SDPA = ALL_ATTENTION_FUNCTIONS['sdpa']


def sdpa_fp32_decode(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    """arm fake32 (control): the fake path with its single-query decode attention computed in fp32 (same cached bf16
    K / V values); prefill and every other call go to the registered sdpa unchanged."""
    if query.shape[2] != 1:
        return SDPA(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
    B, nh, _, D = query.shape
    nkv = key.shape[1]
    qf = query.float().view(B, nkv, nh // nkv, D)
    lg = torch.matmul(qf, key.float().transpose(-1, -2)) * (scaling if scaling is not None else D ** -0.5)
    if isinstance(attention_mask, torch.Tensor):
        m = attention_mask[:, :, -1:, -key.shape[2]:]
        if m.dtype == torch.bool:
            m = torch.zeros(m.shape, device=m.device).masked_fill(~m, float('-inf'))
        lg = lg + m.float().view(B, 1, 1, -1)
    o = torch.matmul(torch.softmax(lg, -1), value.float())  # (B, nkv, R, D)
    return o.view(B, nh, 1, D).transpose(1, 2).contiguous().to(query.dtype), None


def use_fp32_decode(on):
    AttentionInterface.register('sdpa', sdpa_fp32_decode if on else SDPA)


def run(arm, cfg, p, force=None):
    """Returns per-step logits (fp32, GPU) and the timing / memory record."""
    C.set_cfg(M, cfg, 'fake' if arm == 'fake32' else arm)
    use_fp32_decode(arm == 'fake32')
    x = torch.tensor([p['ids']], device=dev)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    cache = C.make_cache(M, 'fake' if arm == 'fake32' else arm)
    t0 = time.time()
    o = M(x, cache=cache, use_cache=True, logits_to_keep=1)
    last = o.logits[0, -1].float()
    torch.cuda.synchronize(); t1 = time.time()
    logits, toks = [], []
    for s in range(a.steps):
        logits.append(last)
        t = int(last.argmax()) if force is None else force[s]
        toks.append(int(last.argmax()))
        if s == a.steps - 1:
            break
        o = M(torch.tensor([[t]], device=dev), cache=cache, use_cache=True)
        last = o.logits[0, -1].float()
    torch.cuda.synchronize(); t2 = time.time()
    use_fp32_decode(False)
    rec = dict(prefill_s=t1 - t0, decode_s=t2 - t1, tok_per_s=(a.steps - 1) / (t2 - t1),
               peak_GiB=torch.cuda.max_memory_allocated() / 2 ** 30, base_GiB=base / 2 ** 30, cache=type(cache).__name__)
    del o, cache
    return torch.stack(logits), toks, rec


_wp = dict(P[0], ids=P[0]['ids'][:512])
_steps = a.steps; a.steps = 4
for _arm in ['fake'] + [x for x in a.arms.split(',') if x != 'fake']:  # warm-up (JIT / triton compile) before any timing
    run(_arm, a.configs.split(',')[0], _wp)
a.steps = _steps
for cfg in a.configs.split(','):
    arms = [x for x in a.arms.split(',') if x != 'old' or cfg in a.old_configs.split(',')]
    for p in P:
        if all((cfg, p['unit'], arm) in DONE for arm in arms if arm != 'fake'):
            continue
        try:
            Lf, tf, rf = run('fake', cfg, p)
        except Exception as e:  # noqa: BLE001
            OUT.write(json.dumps(dict(model=a.model, config=cfg, unit=p['unit'], arm='fake', error=repr(e)[:800],
                                      tb=traceback.format_exc()[-1500:])) + '\n'); OUT.flush()
            continue
        lpf = torch.log_softmax(Lf, -1)
        top2 = torch.topk(Lf, 2, -1).values
        L32 = None
        for arm in arms:
            if arm == 'fake' or (cfg, p['unit'], arm) in DONE:
                continue
            r = dict(model=a.model, config=cfg, unit=p['unit'], task=p['task'], L=p['L'], sha=p['sha'], arm=arm,
                     fake_tokens=tf, fake=rf, fake_text=tok.decode(tf), answer=p['answer'])
            try:
                C.KP.STATS = [] if arm == 'new' else None
                La, ta, ra = run(arm, cfg, p, force=tf)
                lpa = torch.log_softmax(La, -1)
                idx = torch.tensor(tf, device=dev)
                if arm == 'fake32':
                    L32 = La
                elif L32 is not None:  # the packed arm against the fp32-attention control (same tokens)
                    r['vs_fake32'] = dict(top1=torch.argmax(L32, -1).tolist(),
                                          lp32=torch.log_softmax(L32, -1).gather(1, idx[:, None])[:, 0].tolist(),
                                          max_dlogit=(La - L32).abs().amax(-1).tolist())
                r.update(rec=ra, arm_top1=ta,
                         lp_fake=lpf.gather(1, idx[:, None])[:, 0].tolist(),
                         lp_arm=lpa.gather(1, idx[:, None])[:, 0].tolist(),
                         max_dlogit=(La - Lf).abs().amax(-1).tolist(),
                         margin_fake=(top2[:, 0] - top2[:, 1]).tolist(),
                         nonfinite=int((~torch.isfinite(La)).any(-1).sum()),
                         arm_text=tok.decode(ta), error=None)
                if C.KP.STATS:
                    st = torch.stack(C.KP.STATS).view(a.steps - 1, -1)  # steps x layers
                    r['attn_logit_max'] = [[round(v, 2) for v in row] for row in st.tolist()]
            except Exception as e:  # noqa: BLE001
                r.update(error=repr(e)[:800], tb=traceback.format_exc()[-1500:])
                print(f'[parity] ERROR {cfg} {p["unit"]} {arm}: {e!r}', flush=True)
            C.KP.STATS = None
            OUT.write(json.dumps(r) + '\n'); OUT.flush()
            agree = (sum(int(x == y) for x, y in zip(r.get('arm_top1', []), tf)) / len(tf)) if r.get('arm_top1') else None
            print(f'[parity] {a.model} {cfg} {p["unit"]} {arm} agree={agree} err={r["error"] is not None}', flush=True)
        del Lf, lpf
print('[parity] done', flush=True)
