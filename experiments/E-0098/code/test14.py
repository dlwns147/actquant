"""E-0098 exec_14 tests of engine98j (KV group E98_KVG, run with E98_KVG=128). usage: test14.py <test> <case> <out_dir> [NTOK]
  unit  none  no model: (1) codec: ArenaLayer.put then get == fq oracle (score98._fqK / _fqV at group G) bitwise, every width;
              (2) attention kernels (split + chunked ring combine) vs a dense fp64 softmax over get() + ring, every width / mixed widths,
              done in {0, G, ..} and n - done up to 2G - 1 (full ring); extra empty splits bitwise.
  known U2|U3|U4  2 items x NTOK tokens at B 1 (graph off, capture on): stored packed K / V (dequantized by get()) == gen98
              FakeEngine.quantize_row (fake g-G codec) applied to the engine's own rotated K / V, bitwise, every attention layer;
              also the raw codes / scales: put() of the oracle's input reproduces the stored bytes (bitwise byte compare)."""
import engine98j as EJ                        # first (engine98i -> engine98f sets MF before hyb93b)
import engine98i as EI
import engine98f as EF
import json, os, sys, time, types
import torch
import hyb93b as H, hyb93hp as HP, lib97, gen98 as G, packed98 as P, score98 as S8
from sampler import SEED_BASE

test, case, out = sys.argv[1:4]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 700
os.makedirs(out, exist_ok=True); MF = EF.MF; GQ = EJ.KVG
LOG = open(f'{out}/{test}_{case}.log', 'a')
def say(*a):
    m = ' '.join(str(x) for x in a); print(m, flush=True); LOG.write(m + '\n'); LOG.flush()
say(f'engine98j KVG {GQ} ring W {HP.W} P.G {P.G} EF.W {EF.W} e61 KV_G', __import__('e61').KV_G)
assert HP.W == P.W == EF.W == 2 * GQ and P.G == GQ

if test == 'unit':
    torch.manual_seed(0); dev = 'cuda'; res = dict(codec=[], attn=[], kvg=GQ)
    class E_: pass
    nkv, D, R = 4, 256, 4; Hh = nkv * R; Tcap = 4096
    for stages in ([(16, 16, 2048)], [(8, 8, 3072)], [(4, 4, Tcap)], [(3, 3, Tcap)], [(2, 2, Tcap)], [(2, 4, Tcap)], [(3, 2, Tcap)]):
        e = E_(); e.nkv, e.hd, e.dev = nkv, D, dev; e.probe = {0: dict(kind='static', bk=stages[0][0], bv=stages[0][1])}
        Ly = P.ArenaLayer(e, 0, Tcap); wk, wv, T = stages[0]
        assert Ly.wk.shape[2] == 2 * GQ
        dones = torch.tensor([0, GQ, 1024, 1024 + GQ, 2048 - GQ] + [T - GQ] + [2 * GQ] * (MF - 6), dtype=torch.long)[:MF]
        lens = dones + torch.randint(0, 2 * GQ, (MF,)); lens[1] = dones[1] + 2 * GQ - 1        # full ring for row 1
        Kr = {}; Vr = {}; cod = dict(values=0, differ=0)
        for r in range(MF):
            d = int(dones[r])
            K = (torch.randn(nkv, max(d, GQ), D, device=dev) * 2).to(torch.bfloat16); V = torch.randn(nkv, max(d, GQ), D, device=dev).to(torch.bfloat16)
            K[:, :, 0] *= 20                                                         # an outlier channel (K groups run along tokens)
            if d: Ly.put_all(r, 'K', wk, T, K[:, :d]); Ly.put_all(r, 'V', wv, T, V[:, :d])
            Kr[r] = Ly.get(r, 'K', wk, T, d) if d else None; Vr[r] = Ly.get(r, 'V', wv, T, d) if d else None
            if r == 2: Kraw2 = K[:, :d]
            if d and r < 8:
                for g_, x_, w_ in ((Kr[r], S8._fqK(K[:, :d], wk), wk), (Vr[r], S8._fqV(V[:, :d], wv), wv)):
                    cod['values'] += x_.numel(); cod['differ'] += int((g_.view(torch.int16) != x_.view(torch.int16)).sum())
        # group size check: the oracle at G differs from the oracle at 32 (the codec really changed)
        if wk < 16:
            o32 = __import__('e61').fq_masked(Kraw2[None], wk, 32, -2, None)[0]
            cod['K_values_g32_oracle_differs'] = int((o32.view(torch.int16) != Kr[2].view(torch.int16)).sum()); cod['K_values_row2'] = Kr[2].numel()
        res['codec'].append(dict(stage=stages[0], **cod)); say('codec', stages[0], json.dumps(cod))
        Ly.wk.copy_(torch.randn_like(Ly.wk.float()).to(torch.bfloat16)); Ly.wv.copy_(torch.randn_like(Ly.wv.float()).to(torch.bfloat16))
        meta = torch.tensor([[wk, wv, T]] * MF, dtype=torch.int32, device=dev)
        q = torch.randn(MF, Hh, D, device=dev); sc = D ** -0.5
        got = EJ.attend_arena_j(q, Ly, meta, dones.to(dev), lens.to(dev), sc, (Tcap + 1023) // 1024)
        got2 = EJ.attend_arena_j(q, Ly, meta, dones.to(dev), lens.to(dev), sc, 34)
        err = 0.0; W = HP.W
        for r in range(MF):
            d = int(dones[r]); n = int(lens[r]); j = torch.arange(W, device=dev)
            valid = ((j - d) % W) <= (n - d)
            Ks = [Ly.wk[r].float()[:, valid]]; Vs = [Ly.wv[r].float()[:, valid]]
            if d: Ks.insert(0, Kr[r].float()); Vs.insert(0, Vr[r].float())
            Kc = torch.cat(Ks, 1); Vc = torch.cat(Vs, 1)
            s = torch.einsum('hrd,htd->hrt', q[r].view(nkv, R, D).double(), Kc.double()) * sc
            ref = torch.einsum('hrt,htd->hrd', torch.softmax(s, -1), Vc.double()).reshape(Hh, D)
            err = max(err, float((got[r].double() - ref).abs().max()))
        res['attn'].append(dict(stage=stages[0], max_abs_vs_fp64=err, extra_splits_bitwise=bool(torch.equal(got, got2))))
        say('attn', stages[0], 'max abs vs fp64 ref', f'{err:.2e}', 'extra empty splits bitwise', torch.equal(got, got2))
    json.dump(res, open(f'{out}/unit14.json', 'w'), indent=1); say('DONE'); sys.exit(0)

# ------------------------------------------------------------------------------------------------ known (model)
assert test == 'known' and case in ('U2', 'U3', 'U4'), (test, case)
its = json.load(open(f'{lib97.E90}/results/items/items.json'))
first = [x for i in ('math|40', 'math|90') for x in its if x['id'] == i]; order = first + [x for x in its if x not in first]
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids


def upd(s, k, v, *a, **kw):
    if s.e.capture is not None: s.e.capture.setdefault(s.li, []).append((HP.rot(k)[0, :, 0].clone(), HP.rot(v)[0, :, 0].clone()))
    return HP.PKLayer.update(s, k, v, *a, **kw)
P.ArenaLayer.update = upd
_join = EF.SliceF.join
def join(s, r, c1, L):
    K = {i: HP.rot(c1.layers[i].keys[0]) for i in s.e.att}; V = {i: HP.rot(c1.layers[i].values[0]) for i in s.e.att}
    _join(s, r, c1, L)
    if s.e.capture is not None:
        for i in s.e.att: s.e.capture[i] = [(K[i][:, p].clone(), V[i][:, p].clone()) for p in range(L)]
EF.SliceF.join = join

rec = dict(case=case, ntok=NTOK, kvg=GQ, wcheck=wck, items={}, oracle='gen98.FakeEngine.quantize_row (score98._fqK/_fqV at group G) on engine-rotated inputs')
for x in order[:2]:
    eng, ctx = EI.build(model, tok, att, case, None, None, capture=True, check=True, graph=False)
    it = [dict(ids=enc(x), cap=NTOK, key=x['id'], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx'])), top=[], ent=[], marg=[], lp=[])]
    got = {}; info = {}; smp = EF.Sampler('top2')
    def smp2(lg, rows):
        sl = eng._slices[-1] if eng._slices else None
        if sl is not None and sl.items[0] is not None and sl.rows[0] is not None: info['done'] = sl.done.get(0, 0); info['lens'] = int(sl.lens[0])
        return smp(lg, rows)
    L = len(it[0]['ids']); Tmax = ((L + NTOK + 16 + 511) // 512) * 512
    with torch.no_grad(), rt.context(), ctx(): eng.run(it, 1, Tmax, smp2, on_done=lambda y: got.update(gen=list(y['_gen'])))
    sl = eng._slices[-1]; n_end = len(eng.capture[att[0]])
    raw = {i: [torch.stack([c[a] for c in eng.capture[i]], 1) for a in (0, 1)] for i in att}
    stub = types.SimpleNamespace(_target=eng._target)
    fsl = types.SimpleNamespace(done={}, stage=[{}], specs=[eng.specs_of(L)],
                                cache=types.SimpleNamespace(layers={i: types.SimpleNamespace(keys=[raw[i][0].clone()], values=[raw[i][1].clone()]) for i in att}))
    for n in range(L, n_end + 1): G.FakeEngine.quantize_row(stub, fsl, 0, n)
    d = fsl.done[0]
    kv = dict(L=L, n_gen=len(got['gen']), positions=d, engine_done=info.get('done'), engine_lens=info.get('lens'), ring_open=info.get('lens', 0) - info.get('done', 0),
              bitwise=True, values=0, differ=0, max_abs_diff=0.0, bytes=0, bytes_differ=0)
    w = int(case[1])
    for i in att:
        Ly = sl.cache.layers[i]; T = sl.Tcap
        for role, buf in (('K', fsl.cache.layers[i].keys[0]), ('V', fsl.cache.layers[i].values[0])):
            g_ = Ly.get(0, role, w, T, d); e_ = buf[:, :d]
            kv['bitwise'] &= torch.equal(g_.view(torch.int16), e_.view(torch.int16)); kv['values'] += e_.numel()
            kv['differ'] += int((g_.view(torch.int16) != e_.view(torch.int16)).sum())
            kv['max_abs_diff'] = max(kv['max_abs_diff'], float((g_.float() - e_.float()).abs().max()))
        # stored bytes: re-pack the engine's raw rotated inputs [0, d) into a scratch row with the same codec -> identical bytes
        a0 = Ly.ak[0].clone(), Ly.av[0].clone()
        Ly.clear(1); Ly.put_all(1, 'K', w, T, raw[i][0][:, :d]); Ly.put_all(1, 'V', w, T, raw[i][1][:, :d])
        for a_, b_ in ((a0[0], Ly.ak[1]), (a0[1], Ly.av[1])):
            kv['bytes'] += a_.numel(); kv['bytes_differ'] += int((a_ != b_).sum())
    rec['items'][x['id']] = dict(kv=kv, tokens=len(got['gen'])); say(case, x['id'], json.dumps(kv))
    del eng, sl, fsl, raw; import gc; gc.collect(); torch.cuda.empty_cache()
rec['pass'] = all(v['kv']['bitwise'] and v['kv']['bytes_differ'] == 0 for v in rec['items'].values())
json.dump(rec, open(f'{out}/known14_{case}.json', 'w'), indent=1); say('PASS' if rec['pass'] else 'FAIL'); say('DONE')
