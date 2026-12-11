"""E-0100 exec_4 copy of E-0098 test98g.py with the E-0100 arms as cases (R K K2 S Sb S5; fp32-state arms run engine98f.build via EG.build). Original doc: E-0098 exec_11 acceptance tests of the fast state stores (code/state98f.py) in engine98g. usage: test98g.py <test> <case> <out_dir> [NTOK=1024]
tests:
  unit   (no model; case 'none') codec kernels at MF rows on synthetic states for every GDN layer of the frozen GGA plan:
         encode kernel vs statecodecs.fit_codes (values, heads, codes), join packing of torch codes == recon bitwise, PW decode
         (O + sum p v^T) vs torch, fp8 queue codes vs statequant fp8_vec; timings per layer call (kernel vs packed98's torch path)
  batch  as test98f (B1, Bmax, mv, short) + eager (graph off) for every case; B1 also compared with the OLD store's B1
         (results/exec_10/acc/batch_<case>_B1.json, engine98f + packed98.StateStore) when present
  known  1 item x NTOK at B 1, check=True: stored state (decode of the store) vs the torch codec on the same input at every decode
         step and layer; join (prefill) packing bitwise; PW queue vs fp8_vec
cases: S2, S3 (fast store), Sb (= U4 KV + bf16 state, E-0100), S2old / S3old (engine98f + packed98.StateStore, for speed only)"""
import engine98g as EG                       # first: engine98f sets MF before hyb93b
import engine98f as EF
import state98f as SF
import json, os, sys, time, types
import torch
import torch.nn.functional as F
import hyb93b as H, hyb93hp as HP, engine93hq as Q, lib97, gen98 as G, packed98 as P
from sampler import SEED_BASE

test, case, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
os.makedirs(out, exist_ok=True); E98 = os.environ['E98']; MF = EF.MF
J = f'{E98}/results/freeze_s2/rows.json,{E98}/results/freeze_s3/rows.json'
LOG = open(f'{out}/{test}_{case}.log', 'a')
def say(*a):
    m = ' '.join(str(x) for x in a); print(m, flush=True); LOG.write(m + '\n'); LOG.flush()


def tm_(f, n=20):
    f(); torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
    for _ in range(n): f()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / n


if test == 'unit':
    import state98 as S98
    meth = S98.make_method('S3_GGA44'); base = meth
    import statecodecs as C
    from statequant.methods_ext.gga import fp8_vec
    torch.manual_seed(0); dev = torch.device('cuda')
    st = types.SimpleNamespace(lay={li: SF.Layout(b, w, dev) for li, (b, w) in base.plan.items()}, dev=dev)
    enc = lambda j, d, x, s16: SF.FastStore.enc(st, j, d, x, s16)
    dec = lambda j, d, o, oo=None: SF.FastStore.dec(st, j, d, o, oo)
    res = dict(layers=[], MF=MF)
    tot = dict(values=0, differ=0, heads=0, heads_differ=0, join_values=0, join_differ=0, pw_values=0, pw_differ=0, fp8_values=0, fp8_differ=0)
    for li, L in sorted(st.lay.items()):
        bits = L.meta[:, 0]; w = L.w
        # synthetic state: heavy-tailed rows / columns (per-row and per-column scales spanning 3 decades), MF rows
        x = torch.randn(MF, L.H, 128, 128, device=dev) * torch.exp(torch.randn(MF, L.H, 128, 1, device=dev) * 1.5) * torch.exp(torch.randn(MF, L.H, 1, 128, device=dev)) * 1e-2
        src16 = torch.randn_like(x)
        d = dict(codes=torch.zeros(MF, L.NB, dtype=torch.uint8, device=dev), aux=torch.zeros(MF, L.NA, dtype=torch.float16, device=dev))
        ref, z, r_full, c, integer = C.fit_codes(x, bits, base.plan[li][1].to(dev), 32, None)
        ref = torch.where((bits == 16)[None, :, None, None], src16.half().float(), ref)
        SF.ENC_MODE = 'fused'; enc(li, d, x, src16); got = torch.empty_like(x); dec(li, d, got)
        fz = dict(differ=int((got != ref).sum()), heads_differ=int((got != ref).flatten(2).any(-1).sum()), ms=tm_(lambda: enc(li, d, x, src16)))
        SF.ENC_MODE = 'exact'; enc(li, d, x, src16); dec(li, d, got)
        diff = got != ref
        rel = float(((got - ref).abs().amax((-1, -2)) / ref.abs().amax((-1, -2)).clamp_min(1e-30)).max())
        hd = diff.flatten(2).any(-1)
        # join path: torch codes packed in the store layout -> decode must be bitwise
        d2 = dict(codes=torch.zeros_like(d['codes']), aux=torch.zeros_like(d['aux']))
        for h, (b, co, ao, nb, na) in enumerate(L.heads):
            if b == 16: d2['aux'][:, ao:ao + na] = ref[:, h].half().reshape(MF, -1); continue
            off = (z[:, h] + 3) / 2 if b == 2 else z[:, h] + (2 ** (b - 1) - 1)
            d2['codes'][:, co:co + nb] = P.pack_codes(off, b).reshape(MF, -1)
            rr = r_full[:, h][..., ::32] if b == 2 else r_full[:, h][..., :1]; nr = rr[0].numel()
            d2['aux'][:, ao:ao + nr] = rr.half().reshape(MF, -1); d2['aux'][:, ao + nr:ao + na] = c[:, h].half().reshape(MF, -1)
        got2 = torch.empty_like(x); dec(li, d2, got2)
        jd = int((got2 != ref).sum())
        # PW decode: O + sum_j p_j v_j^T in queue order
        M = SF.M_PW
        P8 = torch.randn(MF, M, L.H, 128, device=dev) * 0.1; V8 = torch.randn(MF, M, L.H, 128, device=dev); P8[:, :3] = 0
        cp, sp = SF.fp8_codes(P8); cv, sv = SF.fp8_codes(V8)
        fdiff = int((SF.fp8_vals(cp, sp) != fp8_vec(P8)).sum()) + int((SF.fp8_vals(cv, sv) != fp8_vec(V8)).sum())
        d3 = dict(d2, qp=cp.contiguous(), qps=sp.contiguous(), qv=cv.contiguous(), qvs=sv.contiguous())
        S_ = torch.empty_like(x); O_ = torch.empty_like(x); dec(li, d3, S_, O_)
        Sref = ref.clone()
        for i in range(M): Sref = Sref + fp8_vec(P8[:, i])[..., None] * fp8_vec(V8[:, i])[..., None, :]
        pd = int((S_ != Sref).sum()) + int((O_ != ref).sum())
        # timings (one layer call at MF rows): kernel encode / decode vs packed98's torch path (fit_codes + encode / decode)
        t_enc = tm_(lambda: enc(li, d, x, src16)); t_dec = tm_(lambda: dec(li, d, got)); t_dec_pw = tm_(lambda: dec(li, d3, S_, O_))
        old = P.StateStore.__new__(P.StateStore); old.kind = 'S3_GGA44'; old.base = base
        old.last = (li, z, r_full, c, bits); dd = P.StateStore.encode(old, ref)
        t_fit = tm_(lambda: C.fit_codes(x, bits, w, 32, None), 5); t_oenc = tm_(lambda: P.StateStore.encode(old, ref), 5); t_odec = tm_(lambda: P.StateStore.decode(old, dd), 5)
        r = dict(layer=li, widths={b: int((bits == b).sum()) for b in (2, 4, 6, 8, 16)}, values=x.numel(), differ=int(diff.sum()), heads=hd.numel(), heads_differ=int(hd.sum()),
                 max_abs=float((got - ref).abs().max()), max_rel_head=rel, fused=fz, w_dtype=str(base.plan[li][1].dtype), join_differ=jd, pw_differ=pd, fp8_differ=fdiff,
                 ms=dict(enc=t_enc, dec=t_dec, dec_pw=t_dec_pw, torch_fit=t_fit, torch_pack=t_oenc, torch_unpack=t_odec))
        res['layers'].append(r); say('layer', json.dumps(r))
        for k_, v_ in (('values', x.numel()), ('differ', r['differ']), ('heads', r['heads']), ('heads_differ', r['heads_differ']), ('join_values', x.numel()), ('join_differ', jd),
                       ('pw_values', 2 * x.numel()), ('pw_differ', pd), ('fp8_values', P8.numel() + V8.numel()), ('fp8_differ', fdiff)): tot[k_] += v_
    res['total'] = tot; say('total', json.dumps(tot))
    json.dump(res, open(f'{out}/unit_codec.json', 'w'), indent=1); say('DONE'); sys.exit(0)


# ------------------------------------------------------------------------------------------------ model cases
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
first = [x for i in ('math|40', 'math|90') for x in its if x['id'] == i]; order = first + [x for x in its if x not in first]
model, tok, rt, wck = lib97.load(fp=(case == 'fp')); att = H.Engine(model).att
impl = model.config.get_text_config()._attn_implementation
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
Pmax = max(len(enc(x)) for x in its)
Tm = lambda cap: max(((Pmax + cap + 16 + 511) // 512) * 512, 34304) if cap >= 32768 else ((Pmax + cap + 16 + 511) // 512) * 512
FAST = not case.endswith('old'); cs = case.replace('old', '')
import arms100                                                  # E-0100 exec_4: arms R K K2 S Sb S5 (arms100.ARMS) on engine98g
label, pick, state = arms100.ARMS[cs]
say(f'case {case} label {label} state {state} fast {FAST} MF {MF} attn {impl} wcheck {wck}')


def make(graph=True, capture=False, check=False):
    return EG.build(model, tok, att, label, pick, state, capture=capture, check=check, graph=graph, fast=FAST)


def items_of(use, cap):
    return [dict(ids=enc(x), cap=cap, key=x['id'], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])), top=[], ent=[], marg=[], lp=[]) for x in use]


if test == 'batch':
    eng, ctx = make(); smp = EF.Sampler('top2'); keep = [x['id'] for x in order[:8]]; res = {}
    sb = eng.state_store.bytes_per_seq() if hasattr(eng.state_store, 'bytes_per_seq') else 0
    if eng.state_store is not None: eng.state_store.slices = []
    per = P.seq_bytes(eng, P.up(Tm(32768), 1024)) + 0.05 * 2 ** 30 + sb
    nfit = int((torch.cuda.mem_get_info()[0] - 16 * 2 ** 30) / per) // MF * MF          # exec_11: + packed state bytes, 16 GiB margin (state scratch, graph pools)
    Bmax = min(200, nfit); say('per-seq GiB', per / 2 ** 30, 'fits', nfit, 'Bmax', Bmax)

    def go(name, use, B, Tmax, graph=True, caps=None):
        eng.use_graph = graph and (eng.state_store is None or getattr(eng.state_store, 'graph_ok', False)); eng.graph_info = dict(captured=0, failed=None, replays=0); eng.stats = dict(moves=0, forwards=0)
        eng._slices = []; eng._cur_slice = None; g = {}; ntot = [0]
        if eng.state_store: eng.state_store.slices = []
        if getattr(eng.state_store, 'SS', None) is not None: pass
        torch.cuda.empty_cache()
        it = items_of(use, NTOK)
        if caps:
            for x in it:
                if x['key'] not in keep: x['cap'] = caps
        def on_done(x):
            ntot[0] += len(x['_gen'])
            if x['key'] in keep: g[x['key']] = dict(gen=list(x['_gen']), top=x['top'])
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.no_grad(), rt.context(), ctx(): r = eng.run(it, B, Tmax, smp, on_done=on_done)
        sec = time.time() - t0
        rec = dict(case=case, run=name, B=B, MF=MF, Tmax=Tmax, ntok=NTOK, sec=sec, tok_per_s=ntot[0] / sec, n_tokens=ntot[0], peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                   graph=dict(eng.graph_info), moves=eng.stats['moves'], forwards=eng.stats['forwards'], items=g)
        base = res.get('B1')
        if base:
            rec['same_tokens'] = sum(g[k]['gen'] == base['items'][k]['gen'] for k in keep); rec['same_top2'] = sum(g[k]['top'] == base['items'][k]['top'] for k in keep)
            rec['first_diff'] = [next((i for i, (a, b) in enumerate(zip(g[k]['gen'], base['items'][k]['gen'])) if a != b), None) for k in keep]
        res[name] = rec; json.dump(rec, open(f'{out}/batch_{case}_{name}.json', 'w'))
        say(case, name, f'B {B} Tmax {Tmax} {sec:.0f}s {rec["tok_per_s"]:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB graph {rec["graph"]} moves {rec["moves"]} fwd {rec["forwards"]}',
            f'identical to B1: tokens {rec.get("same_tokens")}/8 top2 {rec.get("same_top2")}/8 first_diff {rec.get("first_diff")}')

    B1 = {}
    fb1 = f'{out}/batch_{case}_B1.json'
    if os.path.exists(fb1): B1 = json.load(open(fb1))['items']; say(case, 'B1 reused from', fb1)      # a finished B1 run of the same code is not repeated
    for x in (order[:8] if not B1 else []):                                  # B 1: each item alone (one slice, slot 0)
        eng._slices = []; it = items_of([x], NTOK)
        if eng.state_store: eng.state_store.slices = []
        with torch.no_grad(), rt.context(), ctx(): eng.run(it, 1, Tm(32768), smp, on_done=lambda y: B1.update({y['key']: dict(gen=list(y['_gen']), top=y['top'])}))
    res['B1'] = dict(items=B1); json.dump(dict(case=case, run='B1', items=B1), open(fb1, 'w')); say(case, 'B1 done')
    fo = f'{E98}/results/exec_10/acc/batch_{cs}_B1.json'
    if FAST and os.path.exists(fo):
        ob = json.load(open(fo))['items']; ks = [k for k in keep if k in ob and k in B1]
        cmpo = dict(n=len(ks), same_tokens=sum(ob[k]['gen'] == B1[k]['gen'] for k in ks),
                    first_diff=[next((i for i, (a, b) in enumerate(zip(B1[k]['gen'], ob[k]['gen'])) if a != b), None) for k in ks])
        json.dump(cmpo, open(f'{out}/batch_{case}_B1_vs_oldstore.json', 'w')); say(case, 'B1 vs old store (engine98f + packed98.StateStore)', json.dumps(cmpo))
    go('Bmax', order[:Bmax], Bmax, Tm(32768))
    fill = order[8:8 + (Bmax - 8)]
    go('mv', fill + order[:8], Bmax, Tm(32768), caps=300)
    go('short', order[:8], 8, Tm(NTOK))
    go('eager', order[:8], 8, Tm(32768), graph=False)
    say('DONE')

elif test == 'known':
    NIT = int(os.environ.get('E98G_KNOWN_ITEMS', '2')); rec = dict(case=case, ntok=NTOK, enc_mode=SF.ENC_MODE, items={})
    for x in order[:NIT]:
        eng, ctx = make(graph=False, check=True); it = items_of([x], NTOK); got = {}
        smp = EF.Sampler('top2')
        with torch.no_grad(), rt.context(), ctx(): eng.run(it, 1, Tm(32768), smp, on_done=lambda y: got.update(gen=list(y['_gen'])))
        st = eng.state_store; rec['items'][x['id']] = dict(n=len(got['gen']), mism=dict(st.mism) if st else None); say(case, x['id'], json.dumps(rec['items'][x['id']]))
        for h in (st.handles if st else []): h.remove()
    json.dump(rec, open(f'{out}/known_{case}.json', 'w')); say('DONE')

elif test == 'speed':                                    # one run: B = E98G_B items (default 2 MF) x NTOK tokens, graph on; tok/s, step time, peak
    B = int(os.environ.get('E98G_B', str(2 * MF))); eng, ctx = make(); smp = EF.Sampler('top2'); n = [0]
    it = items_of(order[:B], NTOK); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad(), rt.context(), ctx(): r = eng.run(it, B, Tm(32768), smp, on_done=lambda y: n.__setitem__(0, n[0] + len(y['_gen'])))
    sec = time.time() - t0
    rec = dict(case=case, B=B, ntok=NTOK, enc_mode=SF.ENC_MODE, sec=sec, tok_per_s=n[0] / sec, n_tokens=n[0], calls=r['calls'], peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
               graph=dict(eng.graph_info), moves=eng.stats['moves'])
    json.dump(rec, open(f'{out}/speed_{case}_{SF.ENC_MODE}_B{B}_n{NTOK}.json', 'w')); say('speed', json.dumps(rec)); say('DONE')

