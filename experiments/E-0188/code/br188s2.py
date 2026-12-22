"""E-0188 step 2 (review v2) driver = br188 (E-0185 br185 loop: HX1017 + quad engine, forced rows, stopq EX reference, KL(EX || row) per
step) with
  (1) hook188s2 rows ('arm': dict(kind SCP | SCI, layers all, t0, nw)): the packed 8-bit value-side sidecar on all heads;
  (2) the width plan of the job = env E168_PLAN (spec 'plan' must name it); one plan per job (the engine builds its state store from it);
  (3) save_lp: full log-probs of the row from t_b (the HX job's EX rows), torch.save(out + '.lp_<rid>.pt');
      klext: path of such a file -> per-step KL(EX_HX || row) in the row's 'klx' list [n, kl] (common-reference secondary measure, E-0187);
  (4) RUNTIME ALLOCATION CHECK before the first step: every state tensor of every GDN layer of the slice (codes, aux = the packed state;
      qp, qps, qv, qvs = the PW-S8 queue; f32 / mode = the ls126 harness slab, listed separately, not deployed), bytes per row, plus the
      hook's packed sidecar tensors; checked against (a) the plan file's widths (Lay heads == plan bits per layer), (b) the expected runtime
      bytes from spec 'alloc_expect' (state+queue, sidecar) computed on the CPU by mkplan188s2 from gdn126.Lay; written to info['alloc'];
      a mismatch aborts the job (rc != 0) before any output.
usage: br188s2.py --spec job.json --out out.jsonl --no-graph   (env: env188.sh with E168_PLAN; E93_MF = rows)"""
import os, sys, json, time, argparse
import br184q
B = br184q.B
import torch, numpy as np
torch.set_num_threads(int(os.environ.get('E188_THREADS', '8')))
import ls126, d170, gdn126s as GS
import hook188s2 as HS
from br188 import apply185, forced_at
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97, mathscore as M

STATE = ('codes', 'aux'); QUEUE = ('qp', 'qps', 'qv', 'qvs')


def alloc_report(eng, sl, MF, hook, expect):
    per_row = {}; keys = {}
    for j, d in sl.state['S'].items():
        for k, t in d.items():
            if not torch.is_tensor(t) or t.dim() == 0 or t.shape[0] != MF: continue
            rb = t[0].numel() * t.element_size(); per_row[k] = per_row.get(k, 0) + rb
            keys.setdefault(k, dict(dtype=str(t.dtype), layers=0, shape0=list(t.shape)))['layers'] += 1
    state = sum(per_row.get(k, 0) for k in STATE); queue = sum(per_row.get(k, 0) for k in QUEUE)
    harness = {k: v for k, v in per_row.items() if k not in STATE + QUEUE}
    plan = torch.load(os.environ['E168_PLAN'], map_location='cpu', weights_only=False)['plan']; ks = sorted(plan)
    bits_plan = np.concatenate([plan[k][0].numpy() for k in ks]).astype(int)
    bits_rt = np.concatenate([np.array(eng.state_store.lay[j].bits) for j in sorted(eng.state_store.lay)]).astype(int)
    lay_bytes = sum(nb + 2 * na for j in sorted(eng.state_store.lay) for (b, co, ao, nb, na) in eng.state_store.lay[j].heads)
    sc = hook.alloc_report() if hook is not None else dict(sidecar_bytes_per_row=0)
    rep = dict(per_row=per_row, keys=keys, state_codes_aux=state, queue=queue, state_plus_queue=state + queue, harness_not_deployed=harness,
               lay_heads_bytes=lay_bytes, sidecar=sc, total_deployed_with_sidecar=state + queue + sc['sidecar_bytes_per_row'],
               plan_bits_equal_runtime=bool((bits_plan == bits_rt).all()), hist_runtime={int(w): int((bits_rt == w).sum()) for w in sorted(set(bits_rt.tolist()))},
               expect=expect)
    ok = rep['plan_bits_equal_runtime'] and lay_bytes == state
    if expect:
        ok = ok and expect['state_plus_queue'] == state + queue and expect['sidecar'] == sc['sidecar_bytes_per_row'] and expect.get('bits_sha') in (None, _sha(bits_rt))
    rep['ok'] = bool(ok)
    return rep


def _sha(b):
    import hashlib
    return hashlib.sha256(np.asarray(b, dtype=np.int64).tobytes()).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--spec', required=True); p.add_argument('--out', required=True); p.add_argument('--no-graph', action='store_true')
    p.add_argument('--stat-from', type=int, default=16, help='stats are stored from t_b - this')
    a = p.parse_args()
    spec = json.load(open(a.spec)); rows = spec['rows']
    assert os.path.basename(os.environ['E168_PLAN']) == spec['plan'] + '.pt', ('E-0188 s2: spec plan', spec['plan'], 'env', os.environ['E168_PLAN'])
    need_hook = any(x.get('arm') for x in rows)
    assert a.no_graph, 'E-0188 s2: every job runs eager (--no-graph), hook or not, so all plans share one code path'
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=False)
    TE = tok.convert_tokens_to_ids('</think>'); IM = M.IM_END; EOS = tok.eos_token_id
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'[br188s2] plan {spec["plan"]} rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB hook {need_hook}', flush=True)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    t0 = time.time(); hook = None; lpcache = {}; info = {}
    with torch.no_grad(), rt.context(), ctx():
        sl = eng.slice_cls(eng, Tmax)
        for j, d in sl.state['S'].items(): d['mode'] = d['mode'].clone()
        if need_hook:
            L0 = eng.state_store.lay[0]
            hook = HS.Hook(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev, m=int(spec.get('m', 4)), consts=spec['consts'],
                           pack_init=bool(spec.get('pack_init', True)))
            hook.ss = eng.state_store
            for r, x in enumerate(rows):
                if x.get('arm'): hook.add_arm(r, x['arm'])
            hook.finalize(MF)
        info['alloc'] = alloc_report(eng, sl, MF, hook, spec.get('alloc_expect'))
        print('[br188s2] alloc', json.dumps(info['alloc']), flush=True)
        if not info['alloc']['ok']:
            json.dump(dict(info, plan=os.environ['E168_PLAN'], error='allocation check failed'), open(a.out + '.info.json', 'w'), default=str)
            raise SystemExit('E-0188 s2: runtime allocation != expected (see info.json)')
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
                if x['klext'] not in lpcache: z = torch.load(x['klext'], map_location='cpu'); lpcache[x['klext']] = (int(z['n0']), z['lp'])
                it['klx_n0'], it['klx_lp'] = lpcache[x['klext']]; it['klx'] = []
            if x.get('save_lp'): it['lp_save'] = []
            it['sched'] = sorted([(int(t), list(ac)) for t, ac in x.get('sched', [])] + ([(int(x['t_b']), list(x['actions']))] if x.get('actions') else []), key=lambda z: z[0])
        print(f'[br188s2] admitted {len(rows)} rows {time.time() - t0:.0f}s', flush=True)
        if need_hook: HS.install(hook, ls126, d170, GS)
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
                if 'lp_save' in it and x['t_b'] <= n: it['lp_save'].append(lsm[r].half().cpu())
                if 'klx' in it and 0 <= n - it['klx_n0'] < it['klx_lp'].shape[0]:
                    le = it['klx_lp'][n - it['klx_n0']].to(lsm.device).float(); it['klx'].append([n, round(float((le.exp() * (le - lsm[r])).sum()), 6)])
                if n >= x['t_b'] - a.stat_from: it['st'].append([round(v, 4) for v in S[r]])
                it['_gen'].append(tk[r]); it['next'] = tk[r]
                if len(it['_gen']) >= it['cap'] or (tk[r] in it['stops'] and not forced_at(it, len(it['_gen']) - 1)): fin(r)
            now = time.time()
            if now - last > 60:
                print(f'[br188s2] {now - t0:.0f}s steps {steps} live {len(live)} {steps / (now - tl0):.2f} steps/s', flush=True); last = now
    wall = time.time() - t0
    hres = hook.results() if hook is not None else dict(arms={})
    with open(a.out, 'w') as f:
        for r, it in enumerate(its):
            x = it['x']; g = it['_gen']
            f.write(json.dumps(dict(rid=x['rid'], group=x['group'], t_b=x['t_b'], after=x['after'], kind=x['kind'], actions=x.get('actions', []), sched=x.get('sched', []),
                                    arm=x.get('arm'), prompt_ids=x['prompt_ids'], seed=x['seed'], n_end=x['n_end'], gen=g, stat_from=max(0, x['t_b'] - a.stat_from), st=it['st'],
                                    stopped=bool(g) and g[-1] in (IM, EOS) and not forced_at(it, len(g) - 1), arm_stats=hres['arms'].get(str(r)), klx=it.get('klx'),
                                    plan=spec['plan'], meta=x.get('meta', {}))) + '\n')
            if it.get('lp_save'): torch.save(dict(n0=x['t_b'], lp=torch.stack(it['lp_save'])), a.out + f".lp_{x['rid']}.pt")
    info.update(wall=wall, steps=steps, rows=len(rows), MF=MF, Tmax=Tmax, gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                ls=ls126.STATS, plan=os.environ['E168_PLAN'], hook=need_hook)
    json.dump(info, open(a.out + '.info.json', 'w'), default=str)
    print('[br188s2] done', json.dumps({k: v for k, v in info.items() if k != 'alloc'}, default=str), flush=True)


if __name__ == '__main__': main()
