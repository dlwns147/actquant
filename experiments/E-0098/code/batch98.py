"""E-0098 exec_6: batch-size sanity ("B 1 vs B 16 identical tokens on 8 items") with the production sampler / seeds, first NTOK tokens, and the buffer-length (Tcap) factor held apart from B.
full = buffers sized as in the 200-item production run (cap 32,768); short = sized for cap NTOK (what a smoke with a small --cap allocates).
The 8 items are math|40, math|90 (E-0097 B 192 rows of both are in results/smoke/gs15_ref/*_2items.jsonl) + the first 6 other E-0090 items. B 192 = the first 192 items of that order (the 8 are compared).
usage: batch98.py <out_dir> <arm: A1|A4|Tc4|A3fake> <runs: B:full|short,...> [NTOK]"""
import json, os, sys, time, types
import torch
import torch.nn.functional as F
import hyb93b as H, hyb93hp as HP, engine93hq as Q
import engine97 as E97, lib97, mathscore as M, gen98 as G
from sampler import SEED_BASE, reference_warpers, inverse_cdf

out, arm, runs = sys.argv[1], sys.argv[2], sys.argv[3].split(','); NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 600
E98 = os.environ['E98']; its = json.load(open(f'{lib97.E90}/results/items/items.json'))
first = [x for i in ('math|40', 'math|90') for x in its if x['id'] == i]; order = first + [x for x in its if x not in first]
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att; warp = reference_warpers()
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
Pmax = max(len(enc(x)) for x in its)
Tm = lambda cap: ((Pmax + cap + 16 + 511) // 512) * 512
pickdir = os.environ['E97'] + '/results/picks/'

def engine(cap):
    if arm in ('A1', 'Tc4'):
        P = json.load(open(pickdir + ('Tc_1_uniform.json' if arm == 'A1' else 'Tc_4_knap_long.json')))
        return E97.EnginePKQ97(model, kvb={att[j]: (P['K'][j], P['V'][j]) for j in range(len(att))}, pace_on=False, graph=False, pace=None)
    if arm == 'A4':
        import engine97pg as PG
        return PG.EnginePG97(model, json.load(open(pickdir + 'Tc_6_progressive.json'))['s'], 1414, cap, pace_on=False, graph=False, pace=None)
    A = json.load(open(E98 + '/results/freeze_gs15/rows.json'))
    return G.build(model, tok, att, 'A3', A['A3']['pick'], None)[0]

def choose(lg, it, n):
    s = lg.float().reshape(1, -1); tv = torch.topk(s, 2, -1)
    pr = torch.softmax(warp(None, s), -1); u = torch.rand(1, generator=it['gen'], dtype=torch.float64); j = int(inverse_cdf(pr, u)[0])
    cdf = torch.cumsum(pr[0].double(), 0); lo = float(cdf[j] - pr[0, j])
    it['top2'].append((int(tv.indices[0, 0]), float(tv.values[0, 0]), int(tv.indices[0, 1]), float(tv.values[0, 1])))
    it['edge'].append(min(float(u) - lo, float(cdf[j]) - float(u)))          # distance of the uniform draw to the sampled token's CDF edges
    return j

for spec in runs:
    B, buf = spec.split(':'); B = int(B); cap = 32768 if buf == 'full' else NTOK
    use = order[:max(8, B)] if B > 16 else order[:8] if B != 2 else order[:2]
    items = [dict(ids=enc(x), cap=NTOK, key=x['id'], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])), top2=[], edge=[]) for x in use]
    res = {}; t0 = time.time(); eng = engine(cap); keep = {x['id'] for x in order[:8]}
    def on_done(it):
        if it['key'] in keep: res[it['key']] = dict(gen=list(it['_gen']), top2=it['top2'], edge=it['edge'])
    with torch.no_grad(), rt.context(): eng.run(items, min(B, len(items)), Tm(cap), choose, on_done=on_done)
    json.dump(dict(arm=arm, B=B, buf=buf, Tmax=Tm(cap), Pmax=Pmax, ntok=NTOK, sec=time.time() - t0, items=res), open(f'{out}/{arm}_B{B}_{buf}.json', 'w'))
    print(arm, spec, 'Tmax', Tm(cap), f'{time.time() - t0:.0f}s', flush=True)
    del eng; torch.cuda.empty_cache()

if arm == 'A1':
    # which operation depends on the buffer length: one decode call recomputed with the same data zero-padded from the short to the full Tcap
    eng = engine(NTOK); state = dict(n=0, rows=[])
    full_T = ((Tm(32768) + 1023) // 1024) * 1024
    def parts(Ly, q, scaling, lens, done):
        Hh, D = q.shape[1], q.shape[3]; nkv = Ly.nkv; R_ = Hh // nkv; MF = H.MF; W = HP.W
        qr = q[:, :, 0].float() @ HP.hadamard(D, q.device)
        sc = HP.H_ext().qk_packed(qr.reshape(-1, D).contiguous(), Ly.kc, Ly.kx, Ly.km, Ly.bk, E97.G, float(scaling))
        ar = torch.arange(Ly.Tcap, device=q.device)
        scm = torch.where((ar[None] < done[:, None])[:, None], sc.view(MF, Hh, -1), float('-inf')).view(MF * Hh, -1)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device); wv = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wv[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        P = torch.softmax(torch.cat([scm, ws], -1), -1)
        o = HP.H_ext().pv_packed(P, Ly.vc, Ly.vx, Ly.vm, Ly.bv, E97.G, Ly.Tcap // HP.SPLIT_T).sum(0)
        o2 = o.view(MF, nkv, R_, D) + P[:, Ly.Tcap:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return dict(qk=sc, ring=ws, P=P, pv=o, out=o2.reshape(MF, Hh, D), Tcap=Ly.Tcap)
    base = eng.attend
    def attend(module, q, k, v, scaling):
        Ly = eng._cur_slice.cache.layers[module.layer_idx]; state['n'] += 1
        if state['n'] % 800 == 7:
            pad = types.SimpleNamespace(nkv=Ly.nkv, bk=Ly.bk, bv=Ly.bv, Tcap=full_T, wk=Ly.wk, wv=Ly.wv)
            pad.kc = F.pad(Ly.kc, (0, (full_T - Ly.Tcap) * Ly.bk // 32)); pad.kx = F.pad(Ly.kx, (0, (full_T - Ly.Tcap) // 32)); pad.km = F.pad(Ly.km, (0, (full_T - Ly.Tcap) // 32))
            pad.vc = F.pad(Ly.vc, (0, 0, 0, full_T - Ly.Tcap)); pad.vx = F.pad(Ly.vx, (0, 0, 0, full_T - Ly.Tcap)); pad.vm = F.pad(Ly.vm, (0, 0, 0, full_T - Ly.Tcap))
            a = parts(Ly, q, scaling, eng._cur_lens, eng._cur_done); b = parts(pad, q, scaling, eng._cur_lens, eng._cur_done)
            n = 2 * q.shape[1]                      # heads of the two occupied rows
            Pb = torch.cat([b['P'][:, :a['Tcap']], b['P'][:, b['Tcap']:]], 1)
            d = lambda x, y: (float((x - y).abs().max()), int((x != y).sum()), int(x.numel()))
            state['rows'].append(dict(call=state['n'], layer=module.layer_idx, Tcap_short=a['Tcap'], Tcap_full=b['Tcap'], splits=(a['Tcap'] // HP.SPLIT_T, b['Tcap'] // HP.SPLIT_T),
                qk_scores=d(torch.nan_to_num(a['qk'][:n]), torch.nan_to_num(b['qk'][:n, :a['Tcap']])), ring_scores=d(torch.nan_to_num(a['ring'][:n], neginf=0), torch.nan_to_num(b['ring'][:n], neginf=0)),
                softmax_P=d(a['P'][:n], Pb[:n]), pv_sum=d(a['pv'][:n], b['pv'][:n]), attn_out_fp32=d(a['out'][:2], b['out'][:2]),
                attn_out_bf16=d(a['out'][:2].bfloat16().float(), b['out'][:2].bfloat16().float())))
        return base(module, q, k, v, scaling)
    eng.attend = attend
    items = [dict(ids=enc(x), cap=320, key=x['id'], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])), top2=[], edge=[]) for x in order[:2]]
    with torch.no_grad(), rt.context(): eng.run(items, 2, Tm(NTOK), choose)
    json.dump(state['rows'], open(f'{out}/A1_tcap_ops.json', 'w'), indent=1); print('ops', len(state['rows']), flush=True)
print('DONE')
