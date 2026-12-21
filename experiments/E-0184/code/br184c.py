"""E-0184 br184c = br184b + per-step state-codec EMULATOR on fp32-mode layers (Exp 2 decomposition). Row field
  emu = {"layers": [j...], "op": "near" | "dith" | "lost", "seed": int}: from t_b on (after the row's actions), after every engine step the fp32 slab of those
  layers is replaced by op(S) with the layer's DB7 plan widths (statecodecs.fit_codes scales, group 32; no PW queue: every write is rounded at once):
    near  nearest rounding (the plan's deterministic codes)
    dith  subtractive iid dither: same scales / clipping, error independent across steps (same size, temporal structure destroyed)
    lost  nearest, but elements whose code did not change while the exact state moved (a lost update; clipped elements excluded) keep the exact value
          (= the quantised increment corrected by -e, e = Q(s+u) - Q(s) - u, on the explicit mask only)
    rmask control for lost: same per-row mask RATE as the lost mask at that step, elements drawn at random (clipped excluded)
  emu["every"] = M (default 1): the op runs only every M steps after t_b (M = 8 = the deployed PW fold cadence; exact updates accumulate in between)
  emu["alpha"] = a (default 1): the written state is x + a * (op(x) - x): same error structure, size scaled (dose arm)
  per-step stats of the emulator (mask rate, error norms) are accumulated per row in it['emu_st'].
Original: E-0184 br184b = br184.py + PER-LAYER ls126 modes (each GDN layer its own mode tensor) and layer selectors on actions: "<action>@j1,j2,..." applies to those GDN layers only
(f32_from / eff_from / q_from / stopq / reencode); without "@" all layers (= br184). Initial row mode is set on every layer.
Original docstring: E-0184 branch driver: same-history state swaps in ONE DB7/K3 engine (E-0176 a1 path) with ls126 per-row modes.
Rows: mode 1 = DB7 codec state (GGA + PW-S8, E-0176 a1 arithmetic), mode 0 = exact fp32 state in the ls126 f32 slab (BC-32 arithmetic of the F32-plan arm a2).
Row kinds at admission: 'Q' = chunked prefill with piece quantisation (a1), mode 1; 'F' = prefill without piece quantisation (= F32 plan prefill), mode 0.
Every row is FORCED along its history `hist` (the sampler still draws one uniform per step, so the RNG stream stays aligned with the original run);
when the row has emitted t_b tokens (state has read prompt + hist[:t_b-1]) its `actions` run (before the step that reads hist[t_b-1]), then:
  after='free'   : sampled tokens (row generator) until im_end / eos or n_end emitted tokens
  after='forced' : keeps forcing hist until n_end (teacher-forced read of the original continuation)
Actions (sources are rows of the same group with no actions of their own; read before any target is written):
  f32_from:SRC  target f32 slab := SRC f32 slab, PW queue zeroed, mode 0      (state-only swap to fp32, sustained)
  q_from:SRC    target codes/aux/queue := SRC's, mode 1                       (state-only swap to the DB7 state, quantised thereafter)
  eff_from:SRC  target f32 slab := effective DB7 state of SRC (O + sum_j p_j v_j^T), queue zeroed, mode 0
  stopq         target f32 slab := its own effective DB7 state, queue zeroed, mode 0 (stop quantising from t_b, keep past error)
  reencode      ls126.reencode(target): f32 slab -> DB7 codes, queue emptied, mode 1 (one-shot quantisation)
Per step and live row: chosen token, log p(chosen), log p(</think>), log p(<|im_end|>), entropy, and KL(p_ref || p_row) when the row has klref.
usage: br184.py --spec job.json --out out.jsonl   (env: env184.sh; E93_MF = rows)"""
import os, sys, json, time, argparse
os.environ.setdefault('E93_MF', '256')
os.environ.setdefault('E126_LS', str(1 << 30))     # ls126 on; no automatic switch (modes are set by this driver). E126_LS=0: plain engine (parity runs; no actions)
LSON = int(os.environ['E126_LS']) > 0
os.environ['E126_SPLAN'] = os.environ['E168_PLAN']
import arms126; arms126.pre('K3P')
import engine98y                                     # noqa: F401
import chunk169; chunk169.CK['on'] = int(os.environ.get('E169_CHUNK', '0'))
A100 = arms126.add(); A100.ARMS['K3P'] = ('U3', None, 'S2_GGA_PW')
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import torch
import hyb93b as H, gen98 as G98, lib97, mathscore as M
import state98f as SF, packed98 as P
EMU = False
if LSON: import ls126
from statequant.methods_ext.gga import PureWrite
assert chunk169.CK['on'] == 128 and (not LSON or int(os.environ['E126_LS']) > 10 ** 6)

FP = dict(on=False)
_pw_chunk = PureWrite.step


def _pw_fp(self, ctx):
    """F rows: prompt pieces stay full precision (the F32-plan arm's piece quantisation is the identity); prompt end = the original path."""
    if FP['on']:
        T = ctx.pc.inputs()['k'].shape[1]
        if T > 1 and not ctx.prompt_end:
            if ctx.start: self.layers.pop(ctx.layer, None)
            if self.layers.get(ctx.layer) is None: return ctx.S_out
    return _pw_chunk(self, ctx)


PureWrite.step = _pw_fp


def eff_state(ss, d, j, rows):
    """effective DB7 state O + sum_j p_j v_j^T of rows (decoded in torch from codes / aux / queue): [n, H, K, V] fp32."""
    L = ss.lay[j]; ia = torch.as_tensor(rows, dtype=torch.long, device=ss.dev)
    out = torch.zeros(len(rows), L.H, SF.KD, SF.VD, device=ss.dev)
    deq = engine98y._dec_torch(L, d, ia)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b < 16: out[:, h] = deq[h]
        elif b == 16: out[:, h] = d['aux'][ia, ao:ao + na].float().reshape(len(rows), SF.KD, SF.VD)
        else: out[:, h] = d['aux'][ia, ao:ao + na].contiguous().view(torch.float32).reshape(len(rows), SF.KD, SF.VD)
    for i in range(SF.M_PW):
        p = SF.fp8_vals(d['qp'][ia, i], d['qps'][ia, i]); v = SF.fp8_vals(d['qv'][ia, i], d['qvs'][ia, i])
        out += p[..., :, None] * v[..., None, :]
    return out


QN = ('qp', 'qps', 'qv', 'qvs')


def _sel(a, st):
    if '@' in a:
        a, L = a.split('@'); return a, [int(x) for x in L.split(',')]
    return a, list(st)


def apply_actions(eng, sl, todo, rid2row):
    """todo: [(row, [actions])]; sources read first."""
    ss = eng.state_store; stA = sl.state['S']
    srcs = {}
    for r, acts in todo:
        for a0 in acts:
            a, LL = _sel(a0, stA); st = {j: stA[j] for j in LL}
            if ':' in a:
                k, src = a.split(':'); rs = rid2row[src]
                if k == 'f32_from': srcs[(k, rs)] = {j: d['f32'][rs].clone() for j, d in stA.items()}
                elif k == 'q_from': srcs[(k, rs)] = {j: {n: d[n][rs].clone() for n in ('codes', 'aux') + QN} for j, d in stA.items()}
                elif k == 'eff_from': srcs[(k, rs)] = {j: eff_state(ss, d, j, [rs])[0] for j, d in stA.items()}
    for r, acts in todo:
        for a0 in acts:
            a, LL = _sel(a0, stA); st = {j: stA[j] for j in LL}
            k, src = (a.split(':') + [None])[:2]
            if k in ('f32_from', 'eff_from'):
                X = srcs[(k, rid2row[src])]
                for j, d in st.items():
                    d['f32'][r].copy_(X[j])
                    for n in QN: d[n][r].zero_()
                    d['mode'][r] = 0
            elif k == 'q_from':
                X = srcs[(k, rid2row[src])]
                for j, d in st.items():
                    for n, t in X[j].items(): d[n][r].copy_(t)
                    d['mode'][r] = 1
            elif k == 'stopq':
                for j, d in st.items():
                    d['f32'][r].copy_(eff_state(ss, d, j, [r])[0])
                    for n in QN: d[n][r].zero_()
                    d['mode'][r] = 0
            elif k == 'reencode':
                ia = torch.tensor([r], dtype=torch.long, device=ss.dev)
                ls126._write(ss, {'S': st}, [ia])
                for j, d in st.items():
                    for n in QN: d[n][r].zero_()
                    d['mode'][r] = 1
            else: raise ValueError(a)
    torch.cuda.synchronize()


import statecodecs as SC, collections


def emu_op(x, bits, w, op, gen, prev=None):
    """x [n, H, K, V] fp32 -> (recon, z, clip mask, info). DB7 widths only (2..8)."""
    b = bits.to(x.device); wb = w.to(x.device)[None, :, :, None].float()
    qmax = (2.0 ** (b.clamp_max(8).float() - 1) - 1)[None, :, None, None].expand(1, -1, x.shape[2], 1).clone()
    r = SC._half((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt()); r_full = r.expand_as(x).clone()
    two = b == 2
    if two.any():
        xg = x[:, two].reshape(*x[:, two].shape[:-1], -1, 32)
        r_full[:, two] = SC._half((xg.abs().mean(-1).clamp_min(1e-20) / wb[:, two]).sqrt()).repeat_interleave(32, -1); qmax[:, two] = 3
    y0 = x / r_full
    c = SC._half((y0.abs() / qmax).amax(-2, keepdim=True))
    def near(cols):
        y = y0 / cols; z = torch.round(y).maximum(-qmax).minimum(qmax)
        if two.any(): y2 = y[:, two]; z[:, two] = torch.where(y2 >= 0, 1., -1.) * torch.where(y2.abs() >= 2, 3., 1.)
        return z
    z = near(c); vv = r_full * z; ww = wb.square()
    num = (ww * vv * x).sum(-2, keepdim=True); den = (ww * vv.square()).sum(-2, keepdim=True)
    c = SC._half(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    y = y0 / c; clip = y.abs() > qmax + 0.5
    if two.any(): clip[:, two] = y[:, two].abs() > 4
    if op == 'dith':
        d = torch.rand(x.shape, generator=gen, device=x.device) - 0.5
        z = torch.round(y + d).maximum(-qmax).minimum(qmax); zz = z - d
        if two.any():
            d2 = d[:, two]; z2 = (2 * torch.round((y[:, two] + 1) / 2 + d2) - 1).clamp(-3, 3); z[:, two] = z2; zz[:, two] = z2 - 2 * d2
        zz = torch.where(clip, z, zz)
        return r_full * c * zz, z, clip, r_full * c
    z = near(c)
    return r_full * c * z, z, clip, r_full * c


EMUS = dict(gen=None, prev={}, slot={})


def apply_emu(eng, sl, live):
    """batched over rows: for every (op, layer) the active rows' fp32 slabs are gathered, coded, written back."""
    st = sl.state['S']; ss = eng.state_store
    if EMUS['gen'] is None: EMUS['gen'] = torch.Generator(device=ss.dev).manual_seed(184)
    act = collections.defaultdict(list)
    for r in live:
        it = sl.items[r]; e = it['x'].get('emu')
        if not e or len(it['_gen']) < it['x']['t_b']: continue
        if (len(it['_gen']) - it['x']['t_b']) % int(e.get('every', 1)) != 0: continue   # re-encode cadence (deployed PW folds every M_PW = 8 steps)
        for j in e['layers']: act[(e['op'], j)].append(r)
    rate = collections.defaultdict(list)
    for (op, j), rows in act.items():
        d = st[j]; bits, w = ls126._plan(ss, j); ia = torch.tensor(rows, dtype=torch.long, device=ss.dev); x = d['f32'][ia]
        q, z, clip, sc = emu_op(x, bits, w, op, EMUS['gen'])
        if op in ('lost', 'rmask'):
            key = j
            if key not in EMUS['prev']: EMUS['prev'][key] = torch.full((len(EMUS['slot']),) + tuple(x.shape[1:]), float('nan'), device=ss.dev)
            si = torch.tensor([EMUS['slot'][r] for r in rows], dtype=torch.long, device=ss.dev); qp = EMUS['prev'][key][si]
            two = (bits == 2).to(x.device)[None, :, None, None]
            zo = torch.where(two, torch.where(qp >= 0, 1., -1.) * torch.where((qp / sc).abs() >= 2, 3., 1.), torch.round(qp / sc))
            m = (z == zo) & (x != qp) & ~clip & ~torch.isnan(qp)                  # update absorbed by the rounding (same scales): a lost update
            if op == 'rmask':                                                       # control: random mask, per-row rate matched to the lost mask
                rt = m.flatten(1).float().mean(1).view(-1, 1, 1, 1)
                m = (torch.rand(x.shape, generator=EMUS['gen'], device=x.device) < rt) & ~clip & ~torch.isnan(qp)
            q = torch.where(m, x, q)
            mr = m.flatten(1).float().mean(1).tolist()
            for r, v in zip(rows, mr): rate[r].append(v)
            EMUS['prev'][key][si] = q
        al = torch.tensor([float((sl.items[r]['x']['emu']).get('alpha', 1.0)) for r in rows], device=ss.dev).view(-1, 1, 1, 1)
        if bool((al != 1).any()): q = x + al * (q - x)                         # size knob: error scaled by alpha, structure (sign, timing) kept
        d['f32'][ia] = q
    for r, v in rate.items():
        it = sl.items[r]; es = it.setdefault('emu_st', [])
        if len(es) < 16384: es.append(round(sum(v) / len(v), 5))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--spec', required=True); p.add_argument('--out', required=True); p.add_argument('--no-graph', action='store_true')
    p.add_argument('--stat-from', type=int, default=16, help='stats are stored from t_b - this')
    a = p.parse_args()
    spec = json.load(open(a.spec)); rows = spec['rows']
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    TE = tok.convert_tokens_to_ids('</think>'); IM = M.IM_END; EOS = tok.eos_token_id
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'[br184] rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB need {MF * per / 2 ** 30:.1f} GiB', flush=True)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    t0 = time.time()
    with torch.no_grad(), rt.context(), ctx():
        sl = eng.slice_cls(eng, Tmax)
        mode = None
        if LSON:
            for j, d in sl.state['S'].items(): d['mode'] = d['mode'].clone()     # per-layer mode tensors (before any graph capture)
        rid2row = {}; its = []
        global EMU; EMU = any(x.get('emu') for x in rows)
        EMUS['slot'] = {}
        for r, x in enumerate(rows):
            g = torch.Generator().manual_seed(int(x['seed']))
            it = dict(x=x, ids=list(x['prompt_ids']), cap=x['n_end'], gen=g, ent=[], marg=[], lp=[], stops=(IM, EOS), st=[], fired=False)
            FP['on'] = x['kind'] == 'F'
            try:
                c1, lg = eng.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            finally: FP['on'] = False
            if LSON:
                for d in sl.state['S'].values(): d['mode'][r] = 0 if x['kind'] == 'F' else 1
            else: assert not x.get('actions')
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r); rid2row[x['rid']] = r
            tk = smp(lg.view(1, -1), [(it, 0)])[0]
            if x['hist'] and len(x['hist']) > 0 and (x['t_b'] > 0 or x['after'] == 'forced'): tk = int(x['hist'][0])
            it['_gen'].append(tk); it['next'] = tk; its.append(it)
        print(f'[br184] admitted {len(rows)} rows {time.time() - t0:.0f}s', flush=True)
        for r, it in enumerate(its):
            if (it['x'].get('emu') or {}).get('op') in ('lost', 'rmask'): EMUS['slot'][r] = len(EMUS['slot'])
        ref = torch.full((MF,), -1, dtype=torch.long)
        for r, it in enumerate(its):
            if it['x'].get('klref'): ref[r] = rid2row[it['x']['klref']]
        refd = ref.to(eng.dev); hasref = (ref >= 0).to(eng.dev); refc = ref.clamp_min(0).to(eng.dev)
        steps = 0; tl0 = time.time(); last = tl0
        def fin(r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); sl.set_meta(r); it['end'] = True
        for r, it in enumerate(its):
            if len(it['_gen']) >= it['cap'] or (it['next'] in it['stops'] and not forced_at(it, 0)): fin(r)
        while any(it is not None for it in sl.items):
            # actions at t_b (before the step that reads hist[t_b - 1])
            todo = []
            for r, it in enumerate(sl.items):
                if it is not None and not it['fired'] and len(it['_gen']) == it['x']['t_b']:
                    it['fired'] = True
                    if it['x'].get('actions'): todo.append((r, it['x']['actions']))
            if todo: apply_actions(eng, sl, todo, rid2row)
            live = [r for r in range(MF) if sl.items[r] is not None]
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([sl.items[r]['next'] for r in live], dtype=torch.long)
            lg = eng.step(sl, toks, MF); steps += 1
            if EMU: apply_emu(eng, sl, live)
            L = lg.float().reshape(MF, -1)
            lsm = torch.log_softmax(L, -1)
            kl = torch.where(hasref, (lsm[refc].exp() * (lsm[refc] - lsm)).sum(-1), torch.zeros_like(lsm[:, 0])) if bool(hasref.any()) else torch.zeros_like(lsm[:, 0])
            ent = -(lsm.exp() * lsm).sum(-1)
            tk = smp(lg.reshape(MF, -1), [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(MF)])
            chosen = torch.zeros(MF, dtype=torch.long)
            for r in live:
                it = sl.items[r]; n = len(it['_gen'])
                if forced_at(it, n): tk[r] = int(it['x']['hist'][n])
                chosen[r] = tk[r]
            cd = chosen.to(eng.dev)
            S = torch.stack([lsm.gather(1, cd[:, None])[:, 0], lsm[:, TE], lsm[:, IM], ent, kl], 1).cpu().tolist()
            for r in live:
                it = sl.items[r]; n = len(it['_gen']); x = it['x']
                if n >= x['t_b'] - a.stat_from: it['st'].append([round(v, 4) for v in S[r]])
                it['_gen'].append(tk[r]); it['next'] = tk[r]
                if len(it['_gen']) >= it['cap'] or (tk[r] in it['stops'] and not forced_at(it, len(it['_gen']) - 1)): fin(r)
            now = time.time()
            if now - last > 60:
                print(f'[br184] {now - t0:.0f}s steps {steps} live {len(live)} {steps / (now - tl0):.2f} steps/s', flush=True); last = now
    wall = time.time() - t0
    with open(a.out, 'w') as f:
        for it in its:
            x = it['x']; g = it['_gen']
            f.write(json.dumps(dict(rid=x['rid'], group=x['group'], t_b=x['t_b'], after=x['after'], kind=x['kind'], actions=x.get('actions', []), seed=x['seed'],
                                    n_end=x['n_end'], emu=x.get('emu'), emu_st=it.get('emu_st'), gen=g, stat_from=max(0, x['t_b'] - a.stat_from), st=it['st'], stopped=bool(g) and g[-1] in (IM, EOS) and not forced_at(it, len(g) - 1),
                                    meta=x.get('meta', {}))) + '\n')
    info = dict(wall=wall, steps=steps, rows=len(rows), MF=MF, Tmax=Tmax, gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                ls=ls126.STATS if LSON else None, plan=os.environ['E168_PLAN'], graph=eng.graph_info if hasattr(eng, 'graph_info') else None)
    json.dump(info, open(a.out + '.info.json', 'w'), default=str)
    print('[br184] done', json.dumps(info, default=str), flush=True)


def forced_at(it, n):
    """is emitted token n (0-based) forced from the history?"""
    x = it['x']; h = x['hist']
    if n >= len(h): return False
    if n < x['t_b']: return True
    return x['after'] == 'forced'


if __name__ == '__main__': main()
