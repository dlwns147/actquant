"""E-0126 p3 oracle for kvh126 (KV widths per unit).
  kvt126.py unit <out.json>
      kernel level, no model: one attention layer, MF 8 rows, nkv 4, D 256, Tcap 4096, done 1,920 (15 g128 groups), random rotated K / V.
      For width maps {(2,3,4,4)/(4,3,3,2) K/V, (3,3,3,3), (4,2,16,8)} : the per-head arena (ArenaLayerH) vs a uniform arena of width w for
      every w used; per head h: (a) get() == the uniform arena's get() of width w_h on head h (bytes), (b) attention output of head h's
      query group == the uniform-w_h kernel's output on that group (bytes, same q / ring), (c) codes / scales bytes of head h's block ==
      the uniform arena's head-h codes / scales.
  kvt126.py eng <arm> <out.pt> [NTOK=640] [NIT=4]
      engine (engine98y + arms126 rows), graph on, B NIT, production sampler: per step and item the top-32 logits (values, ids) and the drawn
      token -> out.pt. Compare HU4 vs R, HU3 vs K, HU2 vs K2 with `kvt126.py cmp a.pt b.pt` (must be bitwise equal)."""
import os, sys, json
mode = sys.argv[1]
if mode == 'cmp':
    import torch
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3]); r = {}
    for k in a['sig']:
        x, y = a['sig'][k], b['sig'][k]; n = min(len(x['gen']), len(y['gen']))
        r[k] = dict(n=n, gen_equal=x['gen'][:n] == y['gen'][:n], tv_equal=bool(torch.equal(x['tv'][:n], y['tv'][:n])), ti_equal=bool(torch.equal(x['ti'][:n], y['ti'][:n])),
                    max_abs=float((x['tv'][:n].float() - y['tv'][:n].float()).abs().max()))
    print(json.dumps(dict(a=sys.argv[2], b=sys.argv[3], all_equal=all(v['gen_equal'] and v['tv_equal'] and v['ti_equal'] for v in r.values()), items=r)))
    sys.exit(0)
if mode == 'unit':
    os.environ['E93_MF'] = '8'
    out = sys.argv[2]
    import engine98y                          # noqa: F401  (first: the engine98x / t chain)
    import kvh126 as KH
    import torch, types
    import packed98 as P, engine98f as EF
    U = KH.ArenaLayerH.__mro__[1]                 # packed98's original ArenaLayer
    MF, nkv, D, Tc, done = P.MF, 4, 256, 4096, 1920
    torch.manual_seed(0); dev = 'cuda'
    K = torch.randn(MF, nkv, done, D, device=dev).to(torch.bfloat16); V = torch.randn(MF, nkv, done, D, device=dev).to(torch.bfloat16)
    R_ = 4; q = torch.randn(MF, nkv * R_, D, device=dev)
    dn = torch.full((MF,), done, dtype=torch.long, device=dev); ln = dn - 1          # ring part empty (a1 = lens + 1 = done)
    nsp = (Tc + EF.SPLIT - 1) // EF.SPLIT
    def mk(spec):
        e = types.SimpleNamespace(probe={0: spec}, nkv=nkv, hd=D, dev=dev, capture=None); return e
    def fill(Ly, wk, wv):
        for r in range(MF): Ly.put_all(r, 'K', wk, Tc, K[r]); Ly.put_all(r, 'V', wv, Tc, V[r])
    res = {}
    for name, bk, bv in (('mix1', (2, 3, 4, 4), (4, 3, 3, 2)), ('u3', (3, 3, 3, 3), (3, 3, 3, 3)), ('mix2', (4, 2, 16, 8), (8, 4, 2, 3))):
        Lh = KH.ArenaLayerH(mk(dict(kind='static', bk=list(bk), bv=list(bv))), 0, Tc); fill(Lh, bk, bv)
        meta_h = torch.tensor([[-1, -1, Tc]] * MF, dtype=torch.int32, device=dev)
        oh = KH.attend_arena_h(q, Lh, meta_h, dn, ln, 0.0625, nsp)
        r_ = dict(bytes_k=Lh.nbk, bytes_v=Lh.nbv, heads={})
        for w in sorted(set(bk) | set(bv)):
            Lu = U(mk(dict(kind='static', bk=w, bv=w)), 0, Tc); fill(Lu, w, w)
            meta_u = torch.tensor([[w, w, Tc]] * MF, dtype=torch.int32, device=dev)
            ou = KH._attend_prev(q, Lu, meta_u, dn, ln, 0.0625, nsp)
            for h in range(nkv):
                for role, wh in (('K', bk[h]), ('V', bv[h])):
                    if wh != w: continue
                    gh = torch.cat([Lh.get(r, role, bk if role == 'K' else bv, Tc, done)[h:h + 1] for r in range(MF)])
                    gu = torch.cat([Lu.get(r, role, w, Tc, done)[h:h + 1] for r in range(MF)])
                    cb = []
                    for r in range(MF):
                        ch = Lh.view_h(r, role, h, w, Tc); cu = Lu.view(r, role, w, Tc)
                        cb += [bool(torch.equal(x.view(-1).view(torch.uint8), y[h:h + 1].contiguous().view(-1).view(torch.uint8))) for x, y in zip(ch, cu) if x is not None]
                    d = r_['heads'].setdefault(f'{h}{role}', {}); d.update(w=w, get_equal=bool(torch.equal(gh, gu)), store_equal=all(cb))
                # attention: head h's query group equals the uniform kernel only if BOTH K and V of h have width w
                if bk[h] == w and bv[h] == w:
                    sl = slice(h * R_, (h + 1) * R_)
                    r_['heads'].setdefault(f'{h}attn', {}).update(w=w, attn_equal=bool(torch.equal(oh[:, sl], ou[:, sl])), max_abs=float((oh[:, sl] - ou[:, sl]).abs().max()))
        # heads with K width != V width: reference = uniform-K-width arena for K and uniform-V-width arena for V mixed in torch (fp32 softmax)
        for h in range(nkv):
            if bk[h] == bv[h]: continue
            Kd = torch.stack([Lh.get(r, 'K', bk, Tc, done)[h] for r in range(MF)]).float(); Vd = torch.stack([Lh.get(r, 'V', bv, Tc, done)[h] for r in range(MF)]).float()
            qq = q[:, h * R_:(h + 1) * R_]; s = torch.einsum('mrd,mtd->mrt', qq, Kd) * 0.0625; p = torch.softmax(s, -1); ref = torch.einsum('mrt,mtd->mrd', p, Vd)
            r_['heads'].setdefault(f'{h}attn', {}).update(wk=bk[h], wv=bv[h], torch_max_abs=float((oh[:, h * R_:(h + 1) * R_] - ref).abs().max()), ref_max=float(ref.abs().max()))
        res[name] = r_; print(name, json.dumps(r_), flush=True)
    res['all_bitwise'] = all(v.get('get_equal', True) and v.get('store_equal', True) and v.get('attn_equal', True) for x in res.values() if isinstance(x, dict) for v in x['heads'].values())
    json.dump(res, open(out, 'w'), indent=1); print('all_bitwise', res['all_bitwise'])
    sys.exit(0)
# ------------------------------------------------------------------------------------------------ eng
arm, out = sys.argv[2], sys.argv[3]; NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 640; NIT = int(sys.argv[5]) if len(sys.argv) > 5 else 4
import arms126; arms126.pre(arm)
import engine98y as EY                       # noqa: F401  (first)
import engine98i as EI
import time, torch
arms126.add()
import hyb93b as H, gen98 as G98, lib97, mathscore as M
from sampler import SEED_BASE
model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve(arm, 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=True)
its = json.load(open(f'{lib97.E90}/results/items/items.json'))[:NIT]
enc = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = [dict(ids=enc(x), cap=NTOK, key=str(x['idx']), stops=(), ent=[], marg=[], lp=[], top=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in its]
sig = {i['key']: dict(ti=[], tv=[], gen=[]) for i in items}
smp = EI.Sampler('prod')


def choose(lg, rows):
    tv, ti = torch.topk(lg.float(), 32, -1); tv, ti = tv.cpu(), ti.cpu(); tk = smp(lg, rows)
    for r, x in enumerate(rows):
        if x is None: continue
        d = sig[x[0]['key']]; d['ti'].append(ti[r]); d['tv'].append(tv[r]); d['gen'].append(tk[r])
    return tk


t = time.time()
with torch.no_grad(), rt.context(), ctx(): r = eng.run(items, NIT, 4096, choose)
kh = sys.modules.get('kvh126')
torch.save(dict(sig={k: dict(ti=torch.stack(v['ti']), tv=torch.stack(v['tv']), gen=v['gen']) for k, v in sig.items()}, arm=arm, kv=lab, sec=time.time() - t,
                kvh=dict(kh.STATS) if kh else None, gpu=torch.cuda.get_device_name()), out)
print(json.dumps(dict(arm=arm, kv=lab, sec=time.time() - t, calls=r['calls'], kvh=dict(kh.STATS) if kh else None, lens={k: len(v['gen']) for k, v in sig.items()})), flush=True)
