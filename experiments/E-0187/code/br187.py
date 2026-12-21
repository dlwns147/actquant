"""E-0187 driver = E-0185 br185 (br184q composition: HX1017 + quad, fixed dither decode in stopq / eff_from; forced / free rows; actions incl.
stopq@layers; KL(p_ref || p_row) per step with klref) with hook187 rows ('arm187': dict(kind D|Q|R, p, t0, nw, force, ex=<EX rid>, ref)).
After every step the per-row encode count TT of deferred rows in a non-commit write is restored (the checkpoint keeps its quad phase).
Outputs: out.jsonl (rows, per-step stats), out.jsonl.heads.npz (per-head stats), out.jsonl.ref.json (gate G2), out.jsonl.info.json.
usage: br187.py --spec job.json --out out.jsonl --no-graph   (env: env185.sh + E187 code dir first on PYTHONPATH; E93_MF = rows)"""
import os, sys, json, time, argparse
import br185
from br185 import B, apply185, forced_at
import torch, numpy as np
import ls126, d170, gdn126s as GS
import hook187 as HK7
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97, mathscore as M


def main():
    p = argparse.ArgumentParser(); p.add_argument('--spec', required=True); p.add_argument('--out', required=True); p.add_argument('--no-graph', action='store_true')
    p.add_argument('--stat-from', type=int, default=16, help='stats are stored from t_b - this')
    a = p.parse_args()
    spec = json.load(open(a.spec)); rows = spec['rows']
    if spec.get('plan'): assert os.path.basename(os.environ['E168_PLAN']) == spec['plan'] + '.pt', ('E-0187: spec plan', spec['plan'], 'env', os.environ['E168_PLAN'])
    need_hook = any(x.get('arm187') for x in rows)
    assert not need_hook or a.no_graph, 'E-0187: hook rows need --no-graph'
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    TE = tok.convert_tokens_to_ids('</think>'); IM = M.IM_END; EOS = tok.eos_token_id
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'[br187] rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB need {MF * per / 2 ** 30:.1f} GiB hook {need_hook}', flush=True)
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
            if x.get('klext'):
                z = torch.load(x['klext'], map_location='cpu'); it['klx_n0'] = int(z['n0']); it['klx_lp'] = z['lp']; it['klx'] = []
            if x.get('save_lp'): it['lp_save'] = []
            it['sched'] = sorted([(int(t), list(ac)) for t, ac in x.get('sched', [])] + ([(int(x['t_b']), list(x['actions']))] if x.get('actions') else []), key=lambda z: z[0])
        print(f'[br187] admitted {len(rows)} rows {time.time() - t0:.0f}s', flush=True)
        if need_hook:
            L0 = eng.state_store.lay[0]
            hook = HK7.Hook187(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev, spare=MF - 1 if spec.get('spare') else None)
            if spec.get('spare'): assert len(rows) <= MF - 1, 'E-0187: the reference shadow needs a spare row'
            for r, it in enumerate(its):
                x = it['x']; c = x.get('arm187')
                if c:
                    c = dict(c)
                    if c.get('ex') is not None: c['ex'] = rid2row[c['ex']]
                    hook.add_arm(r, c)
            HK7.install(hook, ls126, d170, GS)
        ref = torch.full((MF,), -1, dtype=torch.long)
        for r, it in enumerate(its):
            if it['x'].get('klref'): ref[r] = rid2row[it['x']['klref']]
        hasref = (ref >= 0).to(eng.dev); refc = ref.clamp_min(0).to(eng.dev)
        steps = 0; tl0 = time.time(); last = tl0; wstep = []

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
            if hook is not None: hook.pre_step(); tts = time.time()
            lg = eng.step(sl, toks, MF); steps += 1
            if hook is not None:
                hook.step_no += 1
                for r in hook.tt_restore: d170.TT[r] -= 1          # deferred rows: the checkpoint keeps its encode count (phase) until the next commit
                if any(hook.win(r) for r in hook.arms if r in hook.live): torch.cuda.synchronize(); wstep.append(time.time() - tts)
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
                if 'lp_save' in it and x['t_b'] <= n: it['lp_save'].append(lsm[r].half().cpu())
                if 'klx' in it and 0 <= n - it['klx_n0'] < it['klx_lp'].shape[0]:
                    le = it['klx_lp'][n - it['klx_n0']].to(lsm.device).float(); it['klx'].append([n, round(float((le.exp() * (le - lsm[r])).sum()), 6)])
                if n >= x['t_b'] - a.stat_from: it['st'].append([round(v, 4) for v in S[r]])
                it['_gen'].append(tk[r]); it['next'] = tk[r]
                if len(it['_gen']) >= it['cap'] or (tk[r] in it['stops'] and not forced_at(it, len(it['_gen']) - 1)): fin(r)
            now = time.time()
            if now - last > 60:
                print(f'[br187] {now - t0:.0f}s steps {steps} live {len(live)} {steps / (now - tl0):.2f} steps/s', flush=True); last = now
    wall = time.time() - t0
    hres = dict(arms={})
    with open(a.out, 'w') as f:
        for r, it in enumerate(its):
            x = it['x']; g = it['_gen']
            f.write(json.dumps(dict(rid=x['rid'], group=x['group'], t_b=x['t_b'], after=x['after'], kind=x['kind'], actions=x.get('actions', []), sched=x.get('sched', []),
                                    arm=x.get('arm'), probe=x.get('probe', 0), prompt_ids=x['prompt_ids'], seed=x['seed'], n_end=x['n_end'], gen=g, stat_from=max(0, x['t_b'] - a.stat_from), st=it['st'],
                                    stopped=bool(g) and g[-1] in (IM, EOS) and not forced_at(it, len(g) - 1), arm_stats=hres['arms'].get(str(r)), klx=it.get('klx'), meta=x.get('meta', {}))) + '\n')
            if it.get('lp_save'): torch.save(dict(n0=x['t_b'], lp=torch.stack(it['lp_save'])), a.out + f".lp_{x['rid']}.pt")
    if hook is not None and hook.stat:
        res = hook.results(); arr = {}
        for r, st in res.items():
            for k_, v_ in st.items(): arr[f"{its[int(r)]['x']['rid']}|{k_}"] = v_
        np.savez_compressed(a.out + '.heads.npz', **arr)
    if hook is not None and hook.refrep:
        json.dump({its[r]['x']['rid']: v for r, v in hook.refrep.items()}, open(a.out + '.ref.json', 'w'))
    info = dict(wall=wall, steps=steps, rows=len(rows), MF=MF, Tmax=Tmax, gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                ls=ls126.STATS, plan=os.environ['E168_PLAN'], graph=eng.graph_info if hasattr(eng, 'graph_info') else None, hook=need_hook, window_step_s=(sum(wstep) / len(wstep) if wstep else None), window_steps=len(wstep))
    json.dump(info, open(a.out + '.info.json', 'w'), default=str)
    print('[br187] done', json.dumps(info, default=str), flush=True)


if __name__ == '__main__': main()
