"""E-0098 exec_7 GPU tests of the packed paths. usage: test_packed98.py <mode> <case> <out_dir> [NTOK] [B list]
mode known: 2 items, free generation (production sampler / seeds). KV: packed arena after the run, decoded == gen98.FakeEngine.quantize_row applied to the raw K / V this engine produced (bitwise).
            State: every store, decode(packed) == the codec's fake value (mismatch count).
mode batch: the 8 items of batch98 at each B of the list (the first max(8, B) items); tokens of the 8 must be identical across B. B written "16s" = short buffers (cap NTOK).
mode peak:  B items, NTOK tokens at full buffers: peak memory and tokens/s.
cases: A3, A3sq (stage ends / 40, so every stage runs inside the test), U2 (arena vs engine97), A1e97 (the fixed engine97), S2, S3, S4"""
import json, os, sys, time, types
import torch
import hyb93b as H, hyb93hp as HP
import engine97 as E97, lib97, mathscore as M, gen98 as G, packed98 as P
from sampler import SEED_BASE, reference_warpers, inverse_cdf

mode, case, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 600; Bs = sys.argv[5].split(',') if len(sys.argv) > 5 else ['1', '64']
os.makedirs(out, exist_ok=True); E98 = os.environ['E98']
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
first = [x for i in ('math|40', 'math|90') for x in its if x['id'] == i]; order = first + [x for x in its if x not in first]
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att; warp = reference_warpers()
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
Pmax = max(len(enc(x)) for x in its)
Tm = lambda cap: ((Pmax + cap + 16 + 511) // 512) * 512
A = json.load(open(E98 + '/results/freeze_gs15/rows.json'))
sq_pick = dict(schedule={j: [[w, max(64, u // 40) if u < 34816 else u] for w, u in s] for j, s in A['A3']['pick']['schedule'].items()})
CASES = dict(A3=('A3', A['A3']['pick'], None), A3sq=('A3', sq_pick, None), U2=('U2', None, None), S2=('U3', None, 'S2_GGA_PW'), S3=('U3', None, 'S3_GGA44'), S4=('U3', None, (6, False)))


def make(check=False, capture=False):
    if case == 'A1e97':
        pk = json.load(open(os.environ['E97'] + '/results/picks/Tc_1_uniform.json'))
        import contextlib
        return E97.EnginePKQ97(model, kvb={att[j]: (pk['K'][j], pk['V'][j]) for j in range(len(att))}, pace_on=False, graph=False, pace=None), contextlib.nullcontext
    label, pick, state = CASES[case]
    return P.build(model, tok, att, label, pick, state, capture=capture, check=check)


def choose(lg, it, n):
    s = lg.float().reshape(1, -1); tv = torch.topk(s, 2, -1).values
    pr = torch.softmax(warp(None, s), -1); u = torch.rand(1, generator=it['gen'], dtype=torch.float64)
    it['top'].append((float(tv[0, 0]), float(tv[0, 1]))); return int(inverse_cdf(pr, u)[0])


def items_of(use):
    return [dict(ids=enc(x), cap=NTOK, key=x['id'], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])), top=[]) for x in use]


def oracle_kv(eng, L):
    """slot 0 of slice 0 after a one-item run vs gen98's quantize_row on the raw K / V captured from this very run."""
    sl = eng._slices[-1]; label, pick, _ = CASES[case]; res = dict(positions=0, bitwise=True, max_abs_diff=0.0, changed_by_codec=0.0, stages=[])
    n_end = len(eng.capture[att[0]]); Hm = HP.hadamard(eng.hd, eng.dev)
    raw = {i: [((torch.stack([x[a] for x in eng.capture[i]], 1).float() @ Hm).to(torch.bfloat16)) for a in (0, 1)] for i in att}
    stub = types.SimpleNamespace(_target=eng._target)
    fsl = types.SimpleNamespace(done={}, stage=[{}], specs=[G.kv_specs(label, pick, att, L)],
                                cache=types.SimpleNamespace(layers={i: types.SimpleNamespace(keys=[raw[i][0].clone()], values=[raw[i][1].clone()]) for i in att}))
    for n in range(L, n_end + 1): G.FakeEngine.quantize_row(stub, fsl, 0, n)
    d = fsl.done[0]; res['positions'] = d
    for i in att:
        Ly = sl.cache.layers[i]; stages, _, cur = sl_rows[i]; wk, wv, T = stages[cur]; res['stages'].append(cur)
        for role, w, a, buf in (('K', wk, 0, fsl.cache.layers[i].keys[0]), ('V', wv, 1, fsl.cache.layers[i].values[0])):
            got = Ly.get(0, role, w, T, d); exp = buf[:, :d]
            res['bitwise'] &= torch.equal(got, exp); res['max_abs_diff'] = max(res['max_abs_diff'], float((got.float() - exp.float()).abs().max()))
            res['changed_by_codec'] = max(res['changed_by_codec'], float((exp.float() - raw[i][a][:, :d].float()).abs().max()))
    res['engine_done'] = sl_done
    return res


if mode == 'known':
    rec = dict(case=case, ntok=NTOK, wcheck=wck, items={})
    for x in order[:2]:
        kvcase = CASES[case][2] is None
        eng, ctx = make(check=True, capture=kvcase); it = items_of([x]); got = {}
        sl_rows = {}; sl_done = 0
        def on_step(item, n, lg, t):
            global sl_done
            if eng._slices and eng._slices[-1].items[0] is not None:
                sl_rows.update({i: list(v) for i, v in eng._slices[-1].rows[0].items()}); sl_done = eng._slices[-1].done.get(0, 0)
        with torch.no_grad(), rt.context(), ctx(): eng.run(it, 1, Tm(NTOK), choose, on_step=on_step, on_done=lambda i: got.update(gen=list(i['_gen'])))
        # on_step runs before the last pack is overwritten: the slice still holds the row's arena after the run
        r = dict(n=len(got['gen']), gen=got['gen'])
        if kvcase:
            sl = eng._slices[-1]; sl_done = max(sl_done, 0); r['kv'] = oracle_kv(eng, len(it[0]['ids']))
        else:
            st = eng.state_store; r['state_mismatch'] = dict(st.mism); r['state_bytes_per_seq'] = P.slice_state_bytes(eng._slices[-1]) / P.MF
            for h in st.handles: h.remove()
        rec['items'][x['id']] = r
        print(case, x['id'], json.dumps({k: v for k, v in r.items() if k != 'gen'}), flush=True)
        if not kvcase: break                      # the codec wrappers are installed once per process
    json.dump(rec, open(f'{out}/known_{case}.json', 'w'))
elif mode == 'batch':
    eng, ctx = make(); res = {}
    for spec in Bs:
        short = spec.endswith('s'); cap = NTOK if short else 32768
        if spec == 'max':                          # D-070: the largest batch that fits (multiple of 32), capped at the 200 items
            B = min(len(order), int((torch.cuda.mem_get_info()[0] - 10 * 2 ** 30) / (P.seq_bytes(eng, P.up(Tm(32768), 1024)) + 0.05 * 2 ** 30)) // P.MF * P.MF)
        else: B = int(spec.rstrip('s'))
        use = order[:max(8, B)] if B > 1 else order[:8]; keep = {x['id'] for x in order[:8]}; g = {}; eng._slices = []
        if getattr(eng, 'state_store', None): eng.state_store.slices = []
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        ntot = [0]
        def on_done(it):
            ntot[0] += len(it['_gen'])
            if it['key'] in keep: g[it['key']] = dict(gen=list(it['_gen']), top=it['top'])
        with torch.no_grad(), rt.context(), ctx(): eng.run(items_of(use), B, Tm(cap), choose, on_done=on_done)
        kvg = eng._slices[0].nbytes()['kv'] / 2 ** 30; stb = P.slice_state_bytes(eng._slices[0]) / P.MF if getattr(eng, 'state_store', None) else None; eng._slices = []; torch.cuda.empty_cache()
        res[spec] = g
        json.dump(dict(case=case, ntok=NTOK, B=spec, nB=B, tok_per_s=ntot[0] / (time.time() - t0), slice_kv_gib=kvg, state_bytes_per_seq=stb, Tmax=Tm(cap), sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, items=g), open(f'{out}/batch_{case}_B{spec}.json', 'w'))
        base = res[Bs[0]]
        same = sum(g[k]['gen'] == base[k]['gen'] for k in base); sametop = sum(g[k]['top'] == base[k]['top'] for k in base)
        print(case, 'B', spec, B, 'Tmax', Tm(cap), f'{time.time() - t0:.0f}s {ntot[0] / (time.time() - t0):.0f} tok/s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB slice_kv {kvg:.2f}', f'identical to B {Bs[0]}: tokens {same}/8, top-2 logits {sametop}/8', flush=True)
else:                                             # peak: B = the argument, or the largest multiple of 32 that fits
    eng, ctx = make(); B = int(Bs[0])
    if not B:
        per = P.seq_bytes(eng, P.up(Tm(32768), 1024)) + 0.05 * 2 ** 30
        B = int((torch.cuda.mem_get_info()[0] - 10 * 2 ** 30) / per) // P.MF * P.MF
    use = [order[i % len(order)] for i in range(B)]; its_ = items_of(use)
    for n, it in enumerate(its_): it['key'] = n
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); T = {}
    def on_step(it, n, lg, t):
        if it['key'] == B - 1 and n == 1: T['a'] = time.time()
        if it['key'] == B - 1 and n == NTOK - 1: T['b'] = time.time()
    with torch.no_grad(), rt.context(), ctx(): eng.run(its_, B, Tm(32768), choose, on_step=on_step)
    rec = dict(case=case, B=B, ntok=NTOK, tok_per_s=B * (NTOK - 2) / (T['b'] - T['a']), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_bytes_per_seq=P.seq_bytes(eng, P.up(Tm(32768), 1024)),
               slice_kv_gib=eng._slices[0].nbytes()['kv'] / 2 ** 30, state_packed_bytes_per_seq=(P.slice_state_bytes(eng._slices[0]) / P.MF if getattr(eng, 'state_store', None) else None))
    json.dump(rec, open(f'{out}/peak_{case}.json', 'w')); print(json.dumps(rec), flush=True)
print('DONE')
