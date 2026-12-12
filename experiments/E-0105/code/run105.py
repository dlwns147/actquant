"""E-0105 runner on engine98i (E-0098 code imported unchanged; everything new is a subclass / monkeypatch here).
Arms (W4 awqclipstd, KV4 Hadamard KIVI packed arena, think mode, E-0100 sampler and per-item seed SEED_BASE + idx):
  H  --t T : S5 state codec (S2_GGA_PW, engine98i FastStore) for the first T generated tokens of each row; when the row's OWN generated count
             reaches T, its stored state (codes + PW queue) is decoded to fp32 once and the row continues with that fp32 state, no codec
             (per row, inside the tiered / graph-captured slice: HandoffStore keeps an fp32 state F and a per-row flag hp per layer; the decode
             op runs on where(hp, F, decoded codes), drops the PW read-out correction for hp rows and writes the new state back to F).
             T = 0: the row is prefilled without the codec (statequant carry bypassed) and starts on fp32 = R.
  X  --t T : R engine (fp32 state) on prompt + the first T gen_ids of the raw98g S5 row (results/s5_prefix.json), re-prefilled, generator advanced
             by T draws (as H at its switch), continued to the same 32,768 total generated tokens. Output gen_ids = prefix + continuation.
  C        : R with seed SEED_BASE + idx + 1000.   R, S5: plain engine98i rows (references for the unit tests / endpoints).
usage: python run105.py --arm H|X|C|R|S5 [--t T] --out DIR --name NAME [--items f] [--nitems N] [--cap C] [--B B] [--no-graph] [--probe]
--probe (H, tests): no graph; at the first fp32 step of a row, SS[r] (= F[r]) is compared bitwise with the codec's decode of that step."""
import packed98i                                  # engine98i first (before hyb93b)
import engine98i as EI
import engine98f as EF
import argparse, contextlib, json, os, sys, time
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                                    # noqa: F401  (gen98.resolve with E-0100 arms)
import torch
import hyb93b as H, packed98 as P, gen98 as G98, lib97, mathscore as M
import state98f as SF
from sampler import SEED_BASE
import statequant.patch as SP

X105 = os.environ.get('E105', '/SSD/actquant_rloop/work/rloop/experiments/E-0105')
BYPASS = [False]
_carry_call = SP._Carry.__call__


def _carry_bypass(self, *a, **kw):
    if BYPASS[0]: return self.orig(*a, **kw)          # t = 0 prefill: the op R runs (no codec, no PW prepare / read-out)
    return _carry_call(self, *a, **kw)


SP._Carry.__call__ = _carry_bypass
QN = ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')


class HandoffStore(SF.FastStore):
    def __init__(s, model, method):
        super().__init__(model, 'S2_GGA_PW', method=method, check=False)
        s.fp_prefill = False; s.probe = False; s.pending = {}; s.probe_log = []; s.handoffs = 0

    def new_slice(s):
        sl = super().new_slice()
        for j, d in sl['S'].items():
            d['F'] = torch.zeros(P.MF, s.lay[j].H, SF.KD, SF.VD, device=s.dev); d['hp'] = torch.zeros(P.MF, device=s.dev)
        return sl

    def _after(s, j):
        if s.cur is None and s.fp_prefill: return
        return super()._after(j)

    def join(s, sl, r, c1):
        if not s.fp_prefill:
            super().join(sl, r, c1)
            for d in sl.state['S'].values(): d['hp'][r] = 0
            return
        for j, i in enumerate(s.eng_rec):                 # t = 0: fp32 prompt-end state of the codec-free prefill
            rs = c1.layers[i].recurrent_states; key = next(iter(rs)); d = sl.state['S'][j]
            for n in QN: d[n][r] = 0
            d['F'][r].copy_(rs[key][0]); d['hp'][r] = 1; rs[key] = None

    @torch.no_grad()
    def handoff(s, sl, r):
        """row r: logical state O + sum p v^T of the stored codes / queue -> fp32 F[r]; the row runs without the codec from the next step."""
        for j, d in sl.state['S'].items():
            dr = {n: d[n][r:r + 1] for n in QN}
            out = torch.empty(1, s.lay[j].H, SF.KD, SF.VD, device=s.dev); o2 = torch.empty_like(out)
            s.dec(j, dr, out, o2)
            d['F'][r].copy_(out[0]); d['hp'][r] = 1
        s.handoffs += 1
        if s.probe: s.pending[r] = 0                       # layers checked at the next step

    def _decode_op(s, cur, args, kw):
        from statequant.families import Piece
        from statequant.methods_ext.hooks import terms
        sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
        carry = cur; assert isinstance(carry, SP._Carry), type(carry)
        kwn = carry._kwargs(args, kw); op, fam = carry.op, carry.fam; npos = len(args)
        kwn.pop(op.state_arg, None); kwn.pop(op.final_arg, None)
        li = SP._LAYER.get(); assert li == j, (li, j)
        SS = s._scratch(s.lay[j].H)
        PW = type(s.pw)
        SO = s.SO; s.dec(j, d, SS, SO)
        hp = d['hp'] > 0; hpb = hp[:, None, None, None]
        if s.probe and s.pending:                          # eager only: codec decode of this step vs F
            for r in list(s.pending):
                same = bool(torch.equal(SS[r], d['F'][r])); s.probe_log.append(dict(row=r, layer=j, equal=same, max_abs=float((SS[r] - d['F'][r]).abs().max())))
                s.pending[r] += 1
                if s.pending[r] == len(s.lay): del s.pending[r]
        SS.copy_(torch.where(hpb, d['F'], SS))
        pc = Piece(kwn, fam, j, None, None)
        lg, k, beta, v, _ = terms(pc)
        a, k, beta, q, v = lg[:, 0].exp(), k[:, 0], beta[:, 0].float(), pc.inputs()['q'][:, 0].float(), v[:, 0]
        Pj = [SF.fp8_vals(d['qp'][:, i], d['qps'][:, i]) for i in range(SF.M_PW)]
        Vj = [SF.fp8_vals(d['qv'][:, i], d['qvs'][:, i]) for i in range(SF.M_PW)]
        Ap = [PW._A(p, k, beta, a) for p in Pj]
        Rc = [SF.fp8_codes(x) for x in Ap]; R = [SF.fp8_vals(c, sc) for c, sc in Rc]
        dl = 0.
        for vv, r_, ap in zip(Vj, R, Ap): dl = dl + ((r_ - ap) * q).sum(-1, keepdim=True) * vv
        o, Sout = fam.call(op, carry.orig, kwn, {}, SS, npos)
        oc = (o.float() + dl[:, None].reshape(o.shape)).to(o.dtype)
        o = torch.where(hp.view(-1, *([1] * (o.dim() - 1))), o, oc)       # hp rows: the plain op output (R's)
        d['F'].copy_(torch.where(hpb, Sout, d['F']))
        Om = PW._A(SO, k, beta, a)
        Om = Om + R[0][..., None] * Vj[0][..., None, :]
        s.enc(j, d, Om, Sout)
        piv = (s.lay[j].meta[:, 0] == 16)
        live = (~piv)[None, :].float()
        cp, sp = SF.fp8_codes(beta[..., None] * k); cv, sv = SF.fp8_codes(v)
        qp_new = torch.stack([c for c, _ in Rc[1:]] + [cp], 1); qps_new = torch.stack([x for _, x in Rc[1:]] + [sp * live], 1)
        qv_new = torch.cat([d['qv'][:, 1:].clone(), cv[:, None]], 1); qvs_new = torch.cat([d['qvs'][:, 1:].clone(), (sv * live)[:, None]], 1)
        d['qp'].copy_(qp_new); d['qps'].copy_(qps_new); d['qv'].copy_(qv_new); d['qvs'].copy_(qvs_new)
        return o, SS


class EngineH(EI.EngineI):
    """EngineI.run + per-row handoff at the row's own generated count it['t'] and the codec-free prefill for t = 0."""

    def run(s, items, B, Tmax, choose_batch, on_done=None, log=None):
        st = s.state_store; ho = isinstance(st, HandoffStore)
        nsl = (B + EF.MF - 1) // EF.MF; caps = [min(EF.MF, B - k * EF.MF) for k in range(nsl)]
        sls = [s.slice_cls(s, Tmax) for _ in range(nsl)]; q = list(items); nxt = {}; t0 = time.time(); steps = 0

        def after_tok(sl, r, it, tok):
            it['_gen'].append(tok); nxt[(id(sl), r)] = tok
            if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r); return
            if ho and it.get('t') and len(it['_gen']) == it['t']: st.handoff(sl, r); it['switched'] = True

        def admit(sl, r):
            it = q.pop(0)
            if ho: st.fp_prefill = BYPASS[0] = (it.get('t') == 0)
            try:
                c1, lg = s.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            finally:
                if ho: st.fp_prefill = BYPASS[0] = False
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r); it['switched'] = ho and it.get('t') == 0
            after_tok(sl, r, it, choose_batch(lg.view(1, -1), [(it, 0)])[0])

        def fin(sl, r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); nxt.pop((id(sl), r), None); sl.set_meta(r)
            if on_done: on_done(it)

        for k, sl in enumerate(sls):
            for r in range(caps[k]):
                if q: admit(sl, r)
        while any(it is not None for sl in sls for it in sl.items):
            for k, sl in enumerate(sls):
                live = [r for r in range(EF.MF) if sl.items[r] is not None]
                if not live: continue
                if s.tier_ok and not q:
                    m = s.tier_of(len(live)); hi = [r for r in live if r >= m]
                    if hi:
                        free = [r for r in range(m) if sl.items[r] is None]
                        for r, r2 in zip(hi, free):
                            tok = nxt.pop((id(sl), r)); s._move(sl, r, sl, r2); nxt[(id(sl), r2)] = tok
                            if ho and r in st.pending: st.pending[r2] = st.pending.pop(r)
                        live = [r for r in range(EF.MF) if sl.items[r] is not None]
                m = s.tier_of(max(live) + 1)
                toks = torch.full((m,), s.pad_id, dtype=torch.long)
                for r in live: toks[r] = nxt[(id(sl), r)]
                lg = s.step(sl, toks, m); steps += 1
                tk = choose_batch(lg, [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(m)])
                for r in live: after_tok(sl, r, sl.items[r], tk[r])
                for r in range(caps[k]):
                    if sl.items[r] is None and q: admit(sl, r)
            if s.compact and not q and len(sls) > 1 and s.can_compact():
                for kb in range(len(sls) - 1, 0, -1):
                    src = sls[kb]; rows = [r for r in range(EF.MF) if src.items[r] is not None]
                    if not rows: continue
                    free = [(sl, r) for sl in sls[:kb] for r in range(EF.MF) if sl.items[r] is None]
                    if len(free) < len(rows): break
                    for r, (dst, r2) in zip(rows, free):
                        key = (id(src), r); tok = nxt.pop(key); s._move(src, r, dst, r2); nxt[(id(dst), r2)] = tok
            if log and steps % 500 == 0: log(f'[e105] calls {steps} {time.time() - t0:.0f}s tiers {s.tstats}')
        s._cur_slice = None
        if st is not None: st.cur = None
        return dict(calls=steps, wall=time.time() - t0, moves=s.stats['moves'], tiers=dict(s.tstats))


def build(model, tok, att, arm, graph):
    import statequant as sq
    specs_of = lambda L: G98.kv_specs('U4', None, att, L)
    ctx = contextlib.nullcontext; st = None
    if arm in ('H', 'S5'):
        method = G98.S98.make_method('S2_GGA_PW', model, tok)
        st = HandoffStore(model, method) if arm == 'H' else SF.FastStore(model, 'S2_GGA_PW', method=method, check=False)
        ctx = lambda: sq.apply(model, method)
    eng = EngineH(model, specs_of, state_store=st, capture=False, graph=graph)
    if st is not None: P.attach_state(eng, st); assert len(eng.rec) == len(st.gdn)
    eng.gdn = EI.install_gdn(model) if (EI.ON['i'] and EI.CFG['GDN']) else 0
    eng.e98i = dict(EI.CFG, ON=EI.ON['i'], TIERS=EI.TIERS, tier_ok=eng.tier_ok, w4cache=EI.materialize(model), gdn=eng.gdn)
    return eng, ctx


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=['H', 'X', 'C', 'R', 'S5']); p.add_argument('--t', type=int, default=-1)
    p.add_argument('--out', required=True); p.add_argument('--name', required=True); p.add_argument('--items', default=f'{X105}/results/items105.json')
    p.add_argument('--prefix', default=f'{X105}/results/s5_prefix.json'); p.add_argument('--nitems', type=int, default=0); p.add_argument('--cap', type=int, default=32768)
    p.add_argument('--B', type=int, default=0); p.add_argument('--no-graph', action='store_true'); p.add_argument('--probe', action='store_true')
    a = p.parse_args()
    assert (a.arm in ('H', 'X')) == (a.t >= 0), 'H / X need --t'
    its = json.load(open(a.items))
    if a.nitems: its = its[:a.nitems]
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{a.name}.jsonl'; t00 = time.time()
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    eng, ctx = build(model, tok, att, a.arm, graph=not (a.no_graph or a.probe))
    st = eng.state_store
    if a.probe: st.probe = True
    smp = EI.Sampler('prod'); impl = model.config.get_text_config()._attn_implementation
    pre = json.load(open(a.prefix)) if a.arm == 'X' else {}
    done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: return
    items = []
    for x in todo:
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        seed = SEED_BASE + int(x['idx']) + (1000 if a.arm == 'C' else 0); g = torch.Generator().manual_seed(seed)
        it = dict(ids=ids, cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=g, seed=seed, prompt_len=len(ids), prefix=[])
        if a.arm == 'X':
            px = pre[x['id']][:a.t]; assert len(px) == a.t and M.IM_END not in px
            for _ in range(a.t): torch.rand(1, generator=g, dtype=torch.float64)          # the draws H made before its switch
            it.update(ids=ids + px, cap=a.cap - a.t, prefix=px)
        if a.arm == 'H': it['t'] = a.t
        items.append(it)
    Tmax = max(((max(len(i['ids']) for i in items) + max(i['cap'] for i in items) + 16 + 511) // 512) * 512, 34304 if a.cap == 32768 else 0)
    B = a.B
    if not B:                                     # D-070 as packed98i: largest multiple of MF that fits
        sb = st.bytes_per_seq() if st is not None else 0
        if sb: st.slices = []
        free = torch.cuda.mem_get_info()[0]; per = P.seq_bytes(eng, P.up(Tmax, 1024)) + 0.05 * 2 ** 30 + sb
        B = max(EF.MF, int((free - (16 if sb else 10) * 2 ** 30) / per) // EF.MF * EF.MF)
    B = min(B, len(items))
    eng_name = 'p98i-packed-' + {'H': 'S5', 'S5': 'S5'}.get(a.arm, 'R')

    def on_done(it):
        x, g = it['x'], it['prefix'] + it['_gen']; stop = bool(it['_gen']) and it['_gen'][-1] == M.IM_END
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine=eng_name, arm=a.name, base_arm=a.arm, t=a.t, path='packed', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'],
                    subject=x['subject'], cap=32768 if a.cap == 32768 else a.cap, n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=it['prompt_len'], prefix_len=len(it['prefix']),
                    switched=bool(it.get('switched', False)), seed=it['seed'], margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']], ents=[round(v, 3) for v in it['ent']],
                    text=tok.decode(g, skip_special_tokens=False), B=B, MF=EF.MF, Tmax=Tmax, e98i=1, e105=1)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[e105-{a.name}] arm {a.arm} t {a.t} attn {impl} wcheck {wck} MF {EF.MF} B {B} Tmax {Tmax} graph {eng.use_graph} n {len(items)} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, Tmax, smp, on_done=on_done, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    ntok = sum(len(i['_gen']) for i in items); sec = time.time() - tg
    rec = dict(arm=a.name, base_arm=a.arm, t=a.t, cap=a.cap, n=len(todo), attn=impl, MF=EF.MF, B=B, Tmax=Tmax, calls=res['calls'], moves=res['moves'], graph=eng.graph_info, sec=sec, tok_per_s=ntok / sec,
               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, e98i=eng.e98i, tiers=res.get('tiers'), handoffs=getattr(st, 'handoffs', None),
               switched=sum(bool(i.get('switched')) for i in items), gpu=torch.cuda.get_device_name())
    if a.probe: rec['probe'] = dict(n=len(st.probe_log), all_equal=all(z['equal'] for z in st.probe_log), max_abs=max([z['max_abs'] for z in st.probe_log], default=None), pending_left=len(st.pending))
    open(f'{a.out}/timing_{a.name}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[e105-{a.name}] finished {sec:.0f}s {ntok / sec:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB handoffs {rec["handoffs"]} switched {rec["switched"]}' + (f' probe {rec["probe"]}' if a.probe else ''), flush=True)


if __name__ == '__main__': main()
