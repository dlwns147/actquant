"""E-0187 step 4 driver (closing-mechanism test): br187 (stage-1 forced scoring: br184q quad composition, HX1017 + quad, eager, ls126 per-row
modes, stopq via br184b actions) with hook187s4.Hook4 rows, forced along a stage-2 text from the first decode write to its end.
Rows: spec rows of mkspecs187s4 (EX / HX / Q9 / Q9x2 / Q9xH / Q9fc; smoke + Q9s / Q9xA). KL(p_klref || p_row) per step (klref = EX, or Q9 for Q9s).
Per row and decode step n = 1 .. len(text) - 1 (array index n - 1; the logits of step n predict text[n]; text[0] comes from the shared prefill):
  col 0 log p(forced token)   1 log p(</think>)   2 log p(<|im_end|>)   3 entropy   4 KL(klref || row)   5 Q9 phase before the write (-1: no arm)
  col 6 argmax token id       7 log p(argmax)     8 sampler pick == forced token (the row's own seeded stage-2 sampler; 1/0)
Outputs: OUT (one json line per row: rid, group, meta, arm cfg, steps, first_div = first n where the sampler pick != the forced token),
OUT.npz (rid -> float32 [steps, 9]), OUT.info.json (wall, steps, s/step, peak GiB, MF, Tmax, phase / queue checks).
usage: br187s4.py --spec specs/s4a_00.json --out out/s4/s4a_00.jsonl [--max-steps N]   (env: env187.sh; E93_MF = rows; eager only)"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--spec', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--max-steps', type=int, default=0, help='stop after N decode steps (timing smoke)')
A = ap.parse_args(); sys.argv = [sys.argv[0]]
import br185
from br185 import apply185, forced_at
import torch, numpy as np
import ls126, d170, gdn126s as GS
import hook187 as HK7, hook187s4 as HK4
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97, mathscore as M

NC = 9
TE_ID, IM_ID = 248069, 248046


def main():
    spec = json.load(open(A.spec)); rows = spec['rows']
    if spec.get('plan'): assert os.path.basename(os.environ['E168_PLAN']) == spec['plan'] + '.pt', ('E-0187 s4: spec plan', spec['plan'], os.environ['E168_PLAN'])
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=False)
    TE = tok.convert_tokens_to_ids('</think>'); IM = M.IM_END; EOS = tok.eos_token_id
    assert (TE, IM) == (TE_ID, IM_ID), ('token ids differ from the spec builder', TE, IM)
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'[br187s4] rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB need {MF * per / 2 ** 30:.1f} GiB', flush=True)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    t0 = time.time(); checks = {}
    nmax = max(x['n_end'] for x in rows)
    ST = np.full((len(rows), nmax, NC), np.nan, dtype=np.float32)
    with torch.no_grad(), rt.context(), ctx():
        sl = eng.slice_cls(eng, Tmax)
        for j, d in sl.state['S'].items(): d['mode'] = d['mode'].clone()
        rid2row = {}; its = []
        for r, x in enumerate(rows):
            assert x['kind'] == 'Q' and x['after'] == 'forced' and int(x['t_b']) == 1 and x['n_end'] == len(x['hist'])
            g = torch.Generator().manual_seed(int(x['seed']))
            it = dict(x=x, ids=list(x['prompt_ids']), cap=x['n_end'], gen=g, ent=[], marg=[], lp=[], stops=(IM, EOS), fired=set(), first_div=None)
            c1, lg = eng.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            for d in sl.state['S'].values(): d['mode'][r] = 1
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r); rid2row[x['rid']] = r
            tk = int(smp(lg.view(1, -1), [(it, 0)])[0])
            if tk != int(x['hist'][0]): it['first_div'] = 0
            tk = int(x['hist'][0]); it['_gen'].append(tk); it['next'] = tk; its.append(it)
            it['sched'] = [(int(x['t_b']), list(x['actions']))] if x.get('actions') else []
        print(f'[br187s4] admitted {len(rows)} rows {time.time() - t0:.0f}s', flush=True)
        # decode-start convention ('stored' checkpoint): the join leaves the PW queue storage empty for every row
        qn = sum(int(bool(d[k][:len(rows)].any())) for d in sl.state['S'].values() for k in ('qp', 'qps', 'qv', 'qvs'))
        checks['queue_nonzero_tensors_at_decode_start'] = qn
        assert qn == 0, ('E-0187 s4: PW queue not empty at decode start; the stored-checkpoint convention does not hold', qn)
        L0 = eng.state_store.lay[0]
        hook = HK4.Hook4(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev)
        for r, it in enumerate(its):
            c = it['x'].get('arm187')
            if c:
                c = dict(c)
                if c.get('exr') is not None: c['exr'] = rid2row[c['exr']]
                hook.add_arm(r, c)
        HK7.install(hook, ls126, d170, GS)
        ref = torch.full((MF,), -1, dtype=torch.long)
        for r, it in enumerate(its):
            if it['x'].get('klref'): ref[r] = rid2row[it['x']['klref']]
        hasref = (ref >= 0).to(eng.dev); refc = ref.clamp_min(0).to(eng.dev)
        steps = 0; tl0 = time.time(); last = tl0

        def fin(r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); sl.set_meta(r); it['end'] = True
        for r, it in enumerate(its):
            if len(it['_gen']) >= it['cap']: fin(r)
        while any(it is not None for it in sl.items):
            if A.max_steps and steps >= A.max_steps: break
            todo = []
            for r, it in enumerate(sl.items):
                if it is None: continue
                n = len(it['_gen'])
                for i, (t, ac) in enumerate(it['sched']):
                    if t == n and i not in it['fired']: it['fired'].add(i); todo.append((r, ac))
            if todo: apply185(eng, sl, todo, rid2row, hook)
            live = [r for r in range(MF) if sl.items[r] is not None]
            hook.live = set(live); hook.n = {r: len(sl.items[r]['_gen']) for r in live}
            ph = {r: hook.phase(r) for r in live if r in hook.arms}
            hook.pre_step()
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([sl.items[r]['next'] for r in live], dtype=torch.long)
            lg = eng.step(sl, toks, MF); steps += 1
            hook.step_no += 1
            for r in hook.tt_restore: d170.TT[r] -= 1
            hook.post_step()
            Lg = lg.float().reshape(MF, -1)
            lsm = torch.log_softmax(Lg, -1)
            kl = torch.where(hasref, (lsm[refc].exp() * (lsm[refc] - lsm)).sum(-1), torch.zeros_like(lsm[:, 0]))
            ent = -(lsm.exp() * lsm).sum(-1)
            amx = lsm.max(-1)
            samp = smp(lg.reshape(MF, -1), [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(MF)])
            forced = torch.zeros(MF, dtype=torch.long)
            for r in live: forced[r] = int(sl.items[r]['x']['hist'][len(sl.items[r]['_gen'])])
            fd = forced.to(eng.dev)
            S = torch.stack([lsm.gather(1, fd[:, None])[:, 0], lsm[:, TE], lsm[:, IM], ent, kl, amx.indices.float(), amx.values], 1).cpu().numpy()
            for r in live:
                it = sl.items[r]; n = len(it['_gen']); ft = int(forced[r]); sp = int(samp[r])
                ST[r, n - 1, :5] = S[r, :5]; ST[r, n - 1, 5] = ph.get(r, -1); ST[r, n - 1, 6:8] = S[r, 5:7]; ST[r, n - 1, 8] = float(sp == ft)
                if sp != ft and it['first_div'] is None: it['first_div'] = n
                it['_gen'].append(ft); it['next'] = ft
                if len(it['_gen']) >= it['cap']: fin(r)
            now = time.time()
            if now - last > 60:
                print(f'[br187s4] {now - t0:.0f}s steps {steps} live {len(live)} {steps / (now - tl0):.3f} steps/s', flush=True); last = now
        torch.cuda.synchronize(); dec_wall = time.time() - tl0
    wall = time.time() - t0
    arrs = {}
    with open(A.out, 'w') as f:
        for r, it in enumerate(its):
            x = it['x']; ns = len(it['_gen']) - 1
            f.write(json.dumps(dict(rid=x['rid'], group=x['group'], meta=x['meta'], arm187=x.get('arm187'), klref=x.get('klref'), steps=ns,
                                    complete=len(it['_gen']) == x['n_end'], first_div=it['first_div'], seed=x['seed'])) + '\n')
            arrs[x['rid']] = ST[r, :ns]
    np.savez_compressed(A.out + '.npz', **arrs)
    info = dict(wall=wall, decode_wall=dec_wall, steps=steps, s_per_step=dec_wall / max(steps, 1), rows=len(rows), MF=MF, Tmax=Tmax, gpu=torch.cuda.get_device_name(),
                peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, plan=os.environ['E168_PLAN'], checks=checks, max_steps=A.max_steps, ls=ls126.STATS,
                cols=['lp_forced', 'lp_think_end', 'lp_im_end', 'entropy', 'kl_ref', 'phase', 'argmax_id', 'lp_argmax', 'sample_eq_forced'])
    json.dump(info, open(A.out + '.info.json', 'w'), default=str)
    print('[br187s4] done', json.dumps(info, default=str), flush=True)


if __name__ == '__main__': main()
