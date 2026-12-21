"""E-0188 br188 = E-0185 br185 with hook188 (stage-1 arms; spec keys consts, m; hook.ss = state store for the sidecar init). E-0185 doc:
E-0185 branch driver = E-0184 br184q (HX1017 + quad, fixed dither decode in stopq / eff_from) + br184b's driver loop, extended with
  (1) 'sched': [[t, [actions]], ...] per row: action lists fired when the row has emitted t tokens (as t_b / actions; both may be given);
  (2) actions  inject:SRC:+1|-1@layers  target f32 slab (mode 0 rows) += s * (state(SRC) - f32(target)) on those layers, read before any
               target is written (state = SRC's f32 slab where SRC is in mode 0, else its effective quad state O + PW terms, fixed decode);
               s = +1 puts SRC's signed error into the exact row, s = -1 its sign-flipped copy (Exp 2);
               perturb:SEED:EPS@layers  f32 slab += EPS * rms(row state) * N(0,1) (CPU generator (SEED, layer)) (G0a gate, mode-0 rows);
               dinit:SEED:EPS@layers    the same tensor put into the hook's additive correction channel D instead (G0a gate);
               qperturb:SEED:EPS@layers (mode-1 rows, PW queue on) newest PW value vector v_7 += EPS rms N(0,1), re-packed fp8; the applied
                                        state change is p_7 (fp8(v_7 + w) - v_7)^T (G0q gate: direct perturbation of the deployed state);
               qdinit:SEED:EPS@layers   the same p_7 dv^T (computed from the row's own identical state) put into D instead (G0q gate);
  (3) hook185 rows (eager only, --no-graph): 'arm': dict(kind V|O|R|F|G, layers, t0, nw, rank, wq) = Exp 1 residual removal over writes
      t0 .. t0 + nw - 1 (G = no removal, D from dinit only); 'probe': 1 = Exp 0 per-write residual statistics on every GDN layer.
Rows without arm / probe run the deployed path; with no hook row at all the module is the br184q path exactly (graph allowed).
usage: br185.py --spec job.json --out out.jsonl [--no-graph]   (env: env185.sh; E93_MF = rows)"""
import os, sys, json, time, argparse
import br184q                                  # E-0184 quad composition (asserts E170_DM=1, E126_BP=0, chunk 128) + fixed eff_state
B = br184q.B
import torch, numpy as np
torch.set_num_threads(int(os.environ.get('E188_THREADS', '8')))   # v2: the default (= all 64 host cores per process) oversubscribed gs14 (log 12-22)
import ls126, d170, gdn126s as GS
import hook185 as HK
import hook188 as HK8
import state98f as SF
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97, mathscore as M

MINE = ('inject', 'perturb', 'dinit', 'qperturb', 'qdinit')


def src_state(ss, d, j, r):
    return d['f32'][r].clone() if int(d['mode'][r]) == 0 else B.eff_state(ss, d, j, [r])[0]


def apply185(eng, sl, todo, rid2row, hook):
    ss = eng.state_store; stA = sl.state['S']
    srcs = {}
    for r, acts in todo:
        for a0 in acts:
            a, LL = B._sel(a0, stA)
            if a.split(':')[0] == 'inject':
                _, src, sgn = a.split(':'); rs = rid2row[src]
                srcs[(r, a0)] = {j: src_state(ss, stA[j], j, rs) for j in LL}
    std = [(r, [a for a in acts if a.split('@')[0].split(':')[0] not in MINE]) for r, acts in todo]
    std = [(r, a) for r, a in std if a]
    if std: B.apply_actions(eng, sl, std, rid2row)
    for r, acts in todo:
        for a0 in acts:
            a, LL = B._sel(a0, stA); kind = a.split(':')[0]
            if kind not in MINE: continue
            for j in LL: assert int(stA[j]['mode'][r]) == (1 if kind.startswith('q') else 0), ('E-0185', kind, 'wrong row mode', r, j)
            if kind == 'inject':
                s = float(a.split(':')[2])
                for j in LL:
                    f = stA[j]['f32'][r]; f.add_(s * (srcs[(r, a0)][j] - f))
            elif kind == 'perturb':
                _, seed, eps = a.split(':')
                for j in LL:
                    f = stA[j]['f32'][r]; f.add_(float(eps) * HK.gauss_D(int(seed), j, f.shape[0], f).to(f.device))
            elif kind == 'dinit':
                _, seed, eps = a.split(':')
                hook.init_D(r, {j: float(eps) * HK.gauss_D(int(seed), j, stA[j]['f32'].shape[1], stA[j]['f32'][r]) for j in LL})
            elif kind in ('qperturb', 'qdinit'):
                _, seed, eps = a.split(':'); Dd = {}
                for j in LL:
                    d = stA[j]; M = SF.M_PW
                    v0 = SF.fp8_vals(d['qv'][r, M - 1], d['qvs'][r, M - 1])                                  # [H, V]
                    p0 = SF.fp8_vals(d['qp'][r, M - 1], d['qps'][r, M - 1])                                  # [H, K]
                    nv = v0 + float(eps) * HK.gauss_v(int(seed), j, v0.shape[0], v0).to(v0.device)
                    sc = nv.abs().amax(-1) / 448.0; safe = torch.where(sc > 0, sc, torch.ones_like(sc))
                    codes = (nv / safe[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    dv = codes.float() * torch.where(sc > 0, safe, torch.zeros_like(safe))[:, None] - v0
                    if kind == 'qperturb':
                        d['qv'][r, M - 1] = codes.view(torch.uint8); d['qvs'][r, M - 1] = torch.where(sc > 0, safe, torch.zeros_like(safe))
                    else: Dd[j] = p0[:, :, None] * dv[:, None, :]
                if kind == 'qdinit': hook.init_D(r, Dd)
    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--spec', required=True); p.add_argument('--out', required=True); p.add_argument('--no-graph', action='store_true')
    p.add_argument('--stat-from', type=int, default=16, help='stats are stored from t_b - this')
    a = p.parse_args()
    spec = json.load(open(a.spec)); rows = spec['rows']
    if spec.get('plan'): assert os.path.basename(os.environ['E168_PLAN']) == spec['plan'] + '.pt', ('E-0185: spec plan', spec['plan'], 'env', os.environ['E168_PLAN'])
    need_hook = any(x.get('arm') for x in rows)
    assert not any(x.get('probe') or x.get('record') is not None for x in rows), 'E-0188: arms only'
    assert not need_hook or a.no_graph, 'E-0185: hook rows need --no-graph (python hook inside the GDN layer step)'
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    TE = tok.convert_tokens_to_ids('</think>'); IM = M.IM_END; EOS = tok.eos_token_id
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'[br185] rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB need {MF * per / 2 ** 30:.1f} GiB hook {need_hook}', flush=True)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    t0 = time.time(); hook = None
    with torch.no_grad(), rt.context(), ctx():
        sl = eng.slice_cls(eng, Tmax)
        for j, d in sl.state['S'].items(): d['mode'] = d['mode'].clone()     # per-layer mode tensors (br184b)
        rid2row = {}; its = []
        for r, x in enumerate(rows):
            assert x['kind'] == 'Q', 'E-0185: quad rows only (F prefill breaks d170)'
            g = torch.Generator().manual_seed(int(x['seed']))
            it = dict(x=x, ids=list(x['prompt_ids']), cap=x['n_end'], gen=g, ent=[], marg=[], lp=[], stops=(IM, EOS), st=[], fired=set())
            c1, lg = eng.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            for d in sl.state['S'].values(): d['mode'][r] = 1
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r); rid2row[x['rid']] = r
            tk = smp(lg.view(1, -1), [(it, 0)])[0]
            if x['hist'] and len(x['hist']) > 0 and (x['t_b'] > 0 or x['after'] == 'forced'): tk = int(x['hist'][0])
            it['_gen'].append(tk); it['next'] = tk; its.append(it)
            it['sched'] = sorted([(int(t), list(ac)) for t, ac in x.get('sched', [])] + ([(int(x['t_b']), list(x['actions']))] if x.get('actions') else []), key=lambda z: z[0])
        print(f'[br185] admitted {len(rows)} rows {time.time() - t0:.0f}s', flush=True)
        if need_hook:
            L0 = eng.state_store.lay[0]
            hook = HK8.Hook(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev, seed=int(spec.get('seed', 188)), rank=int(spec.get('rank', 8)),
                            m=int(spec.get('m', 4)), consts=spec.get('consts'))
            hook.ss = eng.state_store
            for r, it in enumerate(its):
                x = it['x']
                if x.get('arm'): hook.add_arm(r, x['arm'])
            hook.finalize(MF)
            HK8.install(hook, ls126, d170, GS)
        ref = torch.full((MF,), -1, dtype=torch.long)
        for r, it in enumerate(its):
            if it['x'].get('klref'): ref[r] = rid2row[it['x']['klref']]
        hasref = (ref >= 0).to(eng.dev); refc = ref.clamp_min(0).to(eng.dev)
        steps = 0; tl0 = time.time(); last = tl0

        def fin(r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); sl.set_meta(r); it['end'] = True
        for r, it in enumerate(its):
            if len(it['_gen']) >= it['cap'] or (it['next'] in it['stops'] and not forced_at(it, 0)): fin(r)
        while any(it is not None for it in sl.items):
            todo = []
            for r, it in enumerate(sl.items):
                if it is None: continue
                n = len(it['_gen'])
                for i, (t, ac) in enumerate(it['sched']):
                    if t == n and i not in it['fired']:
                        it['fired'].add(i); todo.append((r, ac))
            if todo: apply185(eng, sl, todo, rid2row, hook)
            live = [r for r in range(MF) if sl.items[r] is not None]
            if hook is not None:
                hook.live = set(live); hook.n = {r: len(sl.items[r]['_gen']) for r in live}
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([sl.items[r]['next'] for r in live], dtype=torch.long)
            lg = eng.step(sl, toks, MF); steps += 1
            if hook is not None: hook.step_no += 1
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
                print(f'[br185] {now - t0:.0f}s steps {steps} live {len(live)} {steps / (now - tl0):.2f} steps/s', flush=True); last = now
    wall = time.time() - t0
    hres = hook.results() if hook is not None else dict(arms={})
    with open(a.out, 'w') as f:
        for r, it in enumerate(its):
            x = it['x']; g = it['_gen']
            f.write(json.dumps(dict(rid=x['rid'], group=x['group'], t_b=x['t_b'], after=x['after'], kind=x['kind'], actions=x.get('actions', []), sched=x.get('sched', []),
                                    arm=x.get('arm'), probe=x.get('probe', 0), prompt_ids=x['prompt_ids'], seed=x['seed'], n_end=x['n_end'], gen=g, stat_from=max(0, x['t_b'] - a.stat_from), st=it['st'],
                                    stopped=bool(g) and g[-1] in (IM, EOS) and not forced_at(it, len(g) - 1), arm_stats=hres['arms'].get(str(r)), meta=x.get('meta', {}))) + '\n')
    if hook is not None and hres.get('cal'): json.dump({its[int(r)]['x']['rid']: v for r, v in hres['cal'].items()}, open(a.out + '.cal.json', 'w'))
    info = dict(wall=wall, steps=steps, rows=len(rows), MF=MF, Tmax=Tmax, gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                ls=ls126.STATS, plan=os.environ['E168_PLAN'], graph=eng.graph_info if hasattr(eng, 'graph_info') else None, hook=need_hook)
    json.dump(info, open(a.out + '.info.json', 'w'), default=str)
    print('[br185] done', json.dumps(info, default=str), flush=True)


def forced_at(it, n):
    """is emitted token n (0-based) forced from the history?"""
    x = it['x']; h = x['hist']
    if n >= len(h): return False
    if n < x['t_b']: return True
    return x['after'] == 'forced'


if __name__ == '__main__': main()
