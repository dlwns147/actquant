"""E-0097 exec_1 known answer (3): teacher-forced dNLL of one component (score97) vs the production decode (EngineR fake rotated KIVI, one component) with the trace forced.
4 fp traces (EngineR no quantization, W4 packed, seeded T 1 / top-k 20 sampling, cap 2,048); + timing of full 16K-token passes."""
import json, os, time, torch
import lib97 as L, hyb93b as H, hyb93hp as HP, score97 as S, engine93hq as Q, arms as A
from e61 import fq_masked, fq_asym, KV_G
OUT = os.environ['E97'] + '/results/smoke'; os.makedirs(OUT, exist_ok=True); GiB = 2 ** 30
model, tok, rt, wck = L.load(); att = H.Engine(model).att
its, ids = L.items(tok, 4, start=10); CAP = 2048


class EngineRC(HP.EngineR):
    """fake rotated reference with ONE component quantized: comp = (layer, part, w)."""
    def __init__(s, model, comp):
        super().__init__(model, kvb={comp[0]: comp[2]}); s.comp = comp

    def _quant_rows(s, layers_get, rows_n, done):
        i, part, w = s.comp
        for r, n in rows_n.items():
            t = s._target(n); d0 = done.get(r, 0)
            if t <= d0: continue
            K, V = layers_get(i)
            if part == 'K': K[r:r + 1, :, d0:t] = fq_masked(K[r:r + 1, :, d0:t], w, KV_G, -2, None)
            else: V[r:r + 1, :, d0:t] = fq_asym(V[r:r + 1, :, d0:t], w, KV_G, -1)
            done[r] = t


def run(eng, items):
    B = len(items); Tmax = ((max(len(i['ids']) for i in items) + max(i['cap'] for i in items) + 16 + 511) // 512) * 512
    with torch.no_grad(), rt.context(): eng.run(items, B, Tmax, lambda lg, it, n: it['choose'](lg, it, n), on_done=lambda it: None)


# 1. traces
def sample_choose(lg, it, n):
    s = lg.float().reshape(-1); tv = torch.topk(s, 20); pr = torch.softmax(tv.values, -1)
    u = torch.multinomial(pr.cpu(), 1, generator=it['g']).item(); return int(tv.indices[u])
gi = [dict(ids=i, cap=CAP, key=k, stops=(__import__('mathscore').IM_END,), g=torch.Generator().manual_seed(970 + k), choose=sample_choose) for k, i in enumerate(ids)]
t0 = time.time(); run(H.Engine.__new__(H.Engine) if False else HP.EngineR(model, kvb=None), gi)
traces = [dict(prompt=it['ids'], gen=list(it['_gen'])) for it in gi]; print('traces', [len(t['gen']) for t in traces], f'{time.time() - t0:.0f}s', flush=True)

# 2. TF fp + decode none
def forced(eng, tr):
    its_ = []
    for k, t in enumerate(tr):
        def ch(lg, it, n, t=t):
            tkn = t['gen'][n]; it['lp'].append(float(torch.log_softmax(lg.float().reshape(-1), -1)[tkn])); return tkn
        its_.append(dict(ids=t['prompt'], cap=len(t['gen']), key=k, stops=(), lp=[], choose=ch))
    run(eng, its_); return [torch.tensor(i['lp'], dtype=torch.float64, device='cuda') for i in its_]
dec0 = forced(HP.EngineR(model, kvb=None), traces)
tf0 = [S.lp_pass(model, t['prompt'] + t['gen'], len(t['prompt'])) for t in traces]
res = dict(wcheck=wck, trace_len=[len(t['gen']) for t in traces], prompt_len=[len(t['prompt']) for t in traces],
           fp_tf_vs_dec_mean_abs_lp=[float((a - b).abs().mean()) for a, b in zip(tf0, dec0)], rows=[])
comps = [(0, 'K', 2), (3, 'V', 2), (7, 'K', 3), (2, 'V', 3), (5, 'K', 4), (6, 'V', 4), (1, 'K', 2), (4, 'V', 2)]
for c in comps:
    decq = forced(EngineRC(model, (att[c[0]], c[1], c[2])), traces)
    for k, t in enumerate(traces):
        lq = S.lp_pass(model, t['prompt'] + t['gen'], len(t['prompt']), comp=c, att=att)
        d_tf, s_tf = S.dnll(tf0[k], lq); d_dec, s_dec = S.dnll(dec0[k], decq[k])
        res['rows'].append(dict(layer_j=c[0], layer=att[c[0]], part=c[1], w=c[2], trace=k, m=len(t['gen']), dnll_tf=d_tf, dnll_dec=d_dec, diff=d_tf - d_dec, short_tf=s_tf, short_dec=s_dec))
        print(res['rows'][-1], flush=True)
res['max_abs_diff'] = max(abs(r['diff']) for r in res['rows']); res['pass'] = res['max_abs_diff'] <= 0.002
# 3. timing of full 16K passes (prompt 1,000 + 16,384 generated; tokens = the traces tiled)
base = sum([t['prompt'] + t['gen'] for t in traces], []); ids16 = (base * 8)[:17384]; Lp = 1000
tm = {}
for name, c in (('fp', None), ('K2_layer0', (0, 'K', 2)), ('V2_layer0', (0, 'V', 2)), ('K2_layer7', (7, 'K', 2))):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); S.lp_pass(model, ids16, Lp, comp=c, att=att); torch.cuda.synchronize()
    tm[name] = dict(sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / GiB); print('time', name, tm[name], flush=True)
res['timing_16k'] = tm
json.dump(res, open(OUT + '/test97.json', 'w'), indent=1); print('PASS' if res['pass'] else 'FAIL', res['max_abs_diff'])
