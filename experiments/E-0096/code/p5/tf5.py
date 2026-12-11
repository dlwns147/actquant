"""E-0096 probe p3: teacher-force fp traces through the HF fake-quant path (E-0090 hybrid90 / p1 rule) and the packed engine
(engine93hq.EnginePKQ, p2 = rotation off) and record per-token NLL of the trace + the K / V each path holds at fixed own positions.

Variants (--var):
  fp          HF, BF16 weights, BF16 KV, fp32 state, batch 1, one teacher-forced chunked pass (2048-token calls; reference NLL and fp K / V)
  hf_pad_pace HF generate, W4 awqclipstd (fake BF16), KIVI-4 (Sess90 = e61 rule), PACE48 state ('a4'), 4 traces left-padded in one batch  [= p1 path]
  hf_pad_fp   same, state fp32 ('a0')
  hf_one_pace same as hf_pad_pace, each trace alone at batch 1 (no padding)
  hf_one_fp   batch 1, state fp32
  eng_fp      EnginePKQ kv4, rotation off (code/p2/norot.py), W4 packed awqclipstd, state fp32 (pace_on False)               [= p2 path]
  eng_pace    same, PACE48 on (pace_on True, 'a4' context, as E-0096 kv2p)
Teacher forcing: logits for generated token n are recorded (fp32 log-softmax) and the trace token is fed (HF: a processor that
leaves only the trace token; engine: choose() returns the trace token). Output: <out>/<var><tag>.pt (--idx i: one trace per process, merged by analyze3.py)."""
import argparse, json, os, sys, time
import torch
from transformers import LogitsProcessorList
p = argparse.ArgumentParser(); p.add_argument('--var', required=True); p.add_argument('--state', default='fp'); p.add_argument('--kv', default='fp'); p.add_argument('--out', required=True)
p.add_argument('--idx', default=''); p.add_argument('--maxlen', type=int, default=0); p.add_argument('--tag', default=''); a = p.parse_args()
POS = [100, 1000, 3000, 6000, 8000]
import arms68 as R, mathscore as M
from e61 import Sess61, KV_G, KV_R, fq_asym, fq_masked
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0096/raw/fp.jsonl')]
its = {x['idx']: x for x in json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json'))}
if a.idx: sel = [int(i) for i in a.idx.split(',')]
else:     # rule: the first 4 rows in items.json order with 8000 <= n_tokens <= 16000 and stopped (not capped)
    order = [x['idx'] for x in json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json'))]
    byi = {r['idx']: r for r in rows}; sel = [i for i in order if 8000 <= byi[i]['n_tokens'] <= 16000 and not byi[i]['hit_cap']][:4]
tr = {r['idx']: r for r in rows if r['idx'] in sel}; tr = [tr[i] for i in sel]
for r in tr:
    assert r['gen_ids'][-1] == M.IM_END
    if a.maxlen: r['gen_ids'] = r['gen_ids'][:a.maxlen]
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
prompts = [tok.apply_chat_template([{'role': 'user', 'content': its[r['idx']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in tr]
pids = [tok(s, add_special_tokens=False).input_ids for s in prompts]
for r, q in zip(tr, pids): assert len(q) == r['prompt_len'], (len(q), r['prompt_len'])
V = a.var; quant = True; pace_on = a.state == 'pace'; t00 = time.time(); assert V.startswith('hf_one')
ws, winfo = R.set_weights(model, 'awqgptq4'); winfo['QW'] = os.environ['QW']
pace = R.calibrate_pace(model, tok)[0] if pace_on else None
wck = None
if V.startswith('eng'):
    sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0096/code/p2'); import norot  # noqa: F401  (Hadamard off, p2)
    import engine93hq as Q, hyb93b as H
    sw = Q.W4Swap(model, os.environ['W4Q'], keep_fake=True); wck = sw.check(); sw.drop_fake(); del ws
    torch.cuda.empty_cache()
for q_ in model.parameters(): q_.requires_grad_(False)
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0067/code'); os.environ.setdefault('GGA_PLAN', '/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/gga_plan.pt')
import contextlib, statequant as sq, statecodecs as C
def state_ctx():
    st = a.state
    if st == 'fp': return contextlib.nullcontext(), None
    if st == 'pace': return sq.apply(model, pace), None
    if st in ('gga', 'gpw'):
        m, c = C.make_arm('gga-rtn' if st == 'gga' else 'gga+pw-rtn', os.environ['GGA_PLAN']); return sq.apply(model, m), c
    if st == 'rtn8': m = sq.rtn(bits=8, axis='k', group=32); return sq.apply(model, m), None
    raise ValueError(st)
BPV = None
if a.state == 'rtn8': BPV = sq.rtn(bits=8, axis='k', group=32).bits_per_value(128, 128)
if a.state in ('gga', 'gpw'):
    pl = torch.load(os.environ['GGA_PLAN'], map_location='cpu')['plan']; BPV = C.bytes_formula(pl, pw_m=8 if a.state == 'gpw' else 0)['bits_per_value']
import arms as A64
res = {r['idx']: dict(nll=[], top1=[], marg=[]) for r in tr}
ATT = [i for i, t in enumerate(model.config.get_text_config().layer_types) if t == 'full_attention']
POS = [q for q in POS if q < min(r['prompt_len'] + len(r['gen_ids']) for r in tr) - 96]
print(f'[p3-{V}] ready {time.time() - t00:.0f}s traces {[(r["idx"], r["prompt_len"], len(r["gen_ids"])) for r in tr]} wcheck {wck}', flush=True)


def rec(d, lg, t):
    lg = lg.float(); lp = torch.log_softmax(lg, -1); tv = torch.topk(lg, 2).values
    d['nll'].append(float(-lp[t])); d['top1'].append(int(torch.argmax(lg))); d['marg'].append(float(tv[0] - tv[1]))


class Sess90(Sess61):
    """hybrid90 / p1 Sess90 (verbatim rule): e61 KIVI with per-layer bits, state 'fp' (PACE runs in rt.context())."""
    def __init__(self, model, b):
        super().__init__(model, dict(w=4, wq=None, kv=4, state='fp')); self.kb = {i: b for i in self.att}; self.vb = dict(self.kb)

    @torch.no_grad()
    def quant_kv(self, cache, valid=None):
        for i in self.att:
            K, V_ = cache.layers[i].keys, cache.layers[i].values
            n = K.shape[-2]; target = ((n - KV_R) // KV_G) * KV_G if n > KV_R else 0; d0 = self.kv_done.get(i, 0)
            if target <= d0: continue
            vm = None if valid is None else valid[:, None, d0:target, None]
            K[:, :, d0:target] = fq_masked(K[:, :, d0:target], self.kb[i], KV_G, -2, vm)
            V_[:, :, d0:target] = fq_asym(V_[:, :, d0:target], self.vb[i], KV_G, -1)
            self.kv_done[i] = target


class Proc90:
    def __init__(self, sess, cache, pmask):
        self.sess, self.cache, self.pmask = sess, cache, pmask

    def __call__(self, input_ids, scores):
        T = self.cache.layers[self.sess.att[0]].keys.shape[-2]; B = self.pmask.shape[0]
        v = torch.cat([self.pmask, torch.ones(B, T - self.pmask.shape[1], dtype=torch.bool, device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, v)
        return scores


class Force:
    """Records the step's logits against the trace token and forces it (after the trace's end: EOT pad, generate's own rule)."""
    def __init__(self, trs, plen):
        self.trs, self.plen = trs, plen

    def __call__(self, input_ids, scores):
        n = input_ids.shape[1] - self.plen; out = torch.full_like(scores, float('-inf'))
        for b, r in enumerate(self.trs):
            g = r['gen_ids']
            t = g[n] if n < len(g) else M.EOT
            if n < len(g): rec(res[r['idx']], scores[b], t)
            out[b, t] = 0.0
        return out


kvcap = {}
if V == 'fp':     # no quantizer anywhere: one teacher-forced pass over prompt + trace in 2048-token chunks (chunked prefill), batch 1
    for r, q in zip(tr, pids):
        x = torch.tensor([q + r['gen_ids'][:-1]], device='cuda'); cache = A64.make_cache(model); P0 = len(q) - 1; t0 = time.time()
        with torch.no_grad():
            for o in range(0, x.shape[1], 2048):
                lg = model(input_ids=x[:, o:o + 2048], past_key_values=cache, use_cache=True).logits[0].float()
                for j in range(lg.shape[0]):
                    n = o + j - P0
                    if 0 <= n < len(r['gen_ids']): rec(res[r['idx']], lg[j], r['gen_ids'][n])
        kvcap[r['idx']] = {i: (cache.layers[i].keys[0, :, POS].float().cpu(), cache.layers[i].values[0, :, POS].float().cpu()) for i in ATT}; kvcap[r['idx']]['pad'] = 0
        print(f'[p3-{V}] trace {r["idx"]} {time.time() - t0:.0f}s', flush=True); del cache; torch.cuda.empty_cache()
elif V.startswith('hf'):
    groups = [[r] for r in tr] if '_one_' in V else [tr]
    for grp in groups:
        enc = tok([prompts[tr.index(r)] for r in grp], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        cache = A64.make_cache(model); pr = []
        if a.kv == 'kv4':
            sess = Sess90(model, 4); pr = [Proc90(sess, cache, enc['attention_mask'].bool())]
        plen = enc['input_ids'].shape[1]; t0 = time.time()
        ctx, cod = state_ctx()
        with torch.no_grad(), ctx:
            model.generate(**enc, past_key_values=cache, max_new_tokens=max(len(r['gen_ids']) for r in grp), do_sample=False, pad_token_id=M.EOT,
                           eos_token_id=M.IM_END, logits_processor=LogitsProcessorList(pr + [Force(grp, plen)]))
        for b, r in enumerate(grp):
            pad = plen - int(enc['attention_mask'][b].sum())
            kvcap[r['idx']] = {i: (cache.layers[i].keys[b, :, [pad + q for q in POS]].float().cpu(), cache.layers[i].values[b, :, [pad + q for q in POS]].float().cpu())
                               for i in ATT}
            kvcap[r['idx']]['pad'] = pad
        print(f'[p3-{V}] group {[r["idx"] for r in grp]} {time.time() - t0:.0f}s', flush=True)
        del cache; torch.cuda.empty_cache()
else:
    eng = Q.EnginePKQ(model, kvb={i: 4 for i in H.Engine(model).att}, pace_on=pace_on, graph=False, pace=pace)
    items = [dict(ids=q, cap=len(r['gen_ids']), key=r['idx'], r=r, stops=(), force=r['gen_ids']) for r, q in zip(tr, pids)]
    Tmax = ((max(len(i['ids']) for i in items) + max(i['cap'] for i in items) + 16 + 511) // 512) * 512

    def choose(lg, it, n):
        r = it['r']; t = r['gen_ids'][n]; rec(res[r['idx']], lg, t)
        if n == len(r['gen_ids']) - 1:          # last step: capture the held K / V of this row before the slot is freed
            for sl in eng._slices:
                for row in range(H.MF):
                    if sl.items[row] is it:
                        d = {}
                        for i in eng.att:
                            Ly = sl.cache.layers[i]; done = sl.done[row]; Kp, Vp = Ly.deq_row(row, done)
                            assert max(POS) < done
                            d[i] = (Kp[:, POS].float().cpu(), Vp[:, POS].float().cpu())
                        d['pad'] = 0; d['done'] = done; d['lens'] = int(sl.lens[row]); kvcap[r['idx']] = d
        return t
    t0 = time.time()
    with torch.no_grad(), rt.context():
        info = eng.run(items, len(items), Tmax, choose, log=lambda m: print(m, flush=True))
    print(f'[p3-{V}] engine {info} {time.time() - t0:.0f}s', flush=True)
for r in tr: assert len(res[r['idx']]['nll']) == len(r['gen_ids']), (r['idx'], len(res[r['idx']]['nll']))
os.makedirs(a.out, exist_ok=True)
torch.save(dict(var=V, state=a.state, kvmode=a.kv, bpv=BPV, traces=[(r['idx'], r['prompt_len'], len(r['gen_ids'])) for r in tr], res=res, kv=kvcap, pos=POS, wcheck=wck, weights=winfo,
                wall=time.time() - t00, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30), f'{a.out}/{V}{a.tag}.pt')
print(f'[p3-{V}] done {time.time() - t00:.0f}s mean nll {[round(sum(res[r["idx"]]["nll"]) / len(res[r["idx"]]["nll"]), 4) for r in tr]}', flush=True)
