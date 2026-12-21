"""E-0187 stage 2 free-generation driver: HX1017+quad (incumbent, = the E-0185 dev-verdict HXR0 path) or Q9+quad (packed deferred commit) on the
same engine (br184q composition: HX1017 plan, quad dither E170_DM=1, chunk 128, AWQ W4, KIVI K3), free to each row's cap, graph mode, one arm per job.
E126_LS=0 (required): the plain packed engine, no ls126 fp32 harness slab (E-0184 D1 gate: LS-on with all rows in mode 1 == LS=0 bitwise, 16/16 x 511
steps; one-plan jobs pair bitwise), so the allocation measured is the deployed one.
  --arm HX : the deployed step: engine98y -> gdn126s.step (per-class auto_max switches) + d170.after (TT += 1 per step).
  --arm Q9 : engine98y's state step is gdn187k.step7(noq=1, dyn=1) on the SAME arrays: the PW queue storage (qp / qps / qv / qvs) holds the 8 pending
             write tuples (gdn187k.carve: k bf16 per key head, fp8 v + fp16 scale, g fp32, beta bf16 = 264 B per slot and value head), no queue
             exists; after the last layer (in the graph): commit rows (ph == 8) TT += 1, ph := 0, others ph += 1. FROZEN CONVENTION: decode-start checkpoint = the stored state the join writes at prompt end (prompt-end
             encode, phase TT0 - 1, pending empty: the join zeroes the queue storage), ph = 0 at the first decode write; decode write i (1-based)
             commits iff i % 9 == 0; commit encode phase = the row's encode count TT (consecutive: TT0, TT0 + 1, ...; non-commit writes neither
             encode nor advance TT, and decode the checkpoint with phase TT - 1 = its own encode phase).
Logged per job (out + '.info.json'): packed allocation of the state store (every tensor of every GDN layer: shape, dtype, bytes per row), state +
queue/pending bytes per row vs the 6,997,856 B ledger, everything else allocated (TT, ph bookkeeping, scratch, KV arena = CUDA memory delta of the
slice), sustained throughput (decode tokens / s over 60 s windows, overall, and over the window with >= 90 % rows live), phase checks.
Output rows = br185 format (dev185 / score187s2 read them).
usage: gen187.py --spec job.json --out out.jsonl --arm HX|Q9 [--no-graph] [--max-steps N] (env: env187.sh; E93_MF = rows)"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--spec', required=True); ap.add_argument('--out', required=True); ap.add_argument('--arm', required=True, choices=['HX', 'Q9'])
ap.add_argument('--no-graph', action='store_true'); ap.add_argument('--max-steps', type=int, default=0, help='stop after N decode steps (parity / allocation smoke)')
ap.add_argument('--dump-logits', default='', help='save the first --max-steps log-softmax rows per row (fp16) for the parity gate')
A = ap.parse_args(); sys.argv = [sys.argv[0]]
import br184q                                  # E-0184 quad composition (asserts E170_DM=1, E126_BP=0, chunk 128) + fixed eff_state
B = br184q.B
import torch
import ls126, d170, gdn126s as GS, gdn187k as G7          # noqa: F401 (ls126: br184q patches it; unused with E126_LS=0)
import state98f as SF
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97, mathscore as M

LEDGER = 6997856
Q9 = dict(ph=None, S=8)


class Q9GS:
    """stands in for gdn126s inside engine98y (engine98y.GS.step(...) with its own kwargs) for the Q9 arm"""
    per_from = staticmethod(GS.per_from)

    @staticmethod
    def step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, NW=4, chk=False, nw=None, per=None, dm=0, tt=None, sb=None, ly=0, mode=None, msel=-1, **kw):
        assert per is not None and dm == 1, 'E-0187 Q9: needs the per-class switches (E126_AUTO) and the quad codec'
        return G7.step7(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, None, 0, 0, 0, noq=1, NW=NW, nw=nw, per=per, chk=chk, qsh=0,
                        mode=mode, msel=msel, dyn=1, ph=Q9['ph'], dm=dm, tt=tt, sb=sb, ly=ly)


def after_q9(j):
    if j == d170.NLAY[0] - 1:          # in the graph: commit rows advance their encode count, pending counts cycle 0..8
        ph = Q9['ph']; com = ph == Q9['S']
        d170.TT.add_(com.to(torch.int32)); ph.copy_(torch.where(com, torch.zeros_like(ph), ph + 1))


def alloc_report(eng, sl, MF, mem0, mem1):
    keys = {}; per_row = {}
    for j, d in sl.state['S'].items():
        for k, t in d.items():
            if not torch.is_tensor(t): continue
            rb = t[0].numel() * t.element_size() if t.dim() > 0 and t.shape[0] == MF else 0
            if k == 'mode' and j > 0 and t.data_ptr() == sl.state['S'][0]['mode'].data_ptr(): continue
            per_row[k] = per_row.get(k, 0) + rb
            keys.setdefault(k, dict(shape=list(t.shape), dtype=str(t.dtype), layers=0, bytes_total=0)); keys[k]['layers'] += 1; keys[k]['bytes_total'] += t.numel() * t.element_size()
    state = per_row.get('codes', 0) + per_row.get('aux', 0); queue = sum(per_row.get(k, 0) for k in ('qp', 'qps', 'qv', 'qvs'))
    other = {k: v for k, v in per_row.items() if k not in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs')}
    ss = eng.state_store
    extra = dict(TT_bytes_per_row=4, ph_bytes_per_row=4 if A.arm == 'Q9' else 0,
                 scratch_SS=(list(ss.SS.shape), ss.SS.numel() * 4) if getattr(ss, 'SS', None) is not None else None,
                 scratch_SO=(list(ss.SO.shape), ss.SO.numel() * 4) if getattr(ss, 'SO', None) is not None else None)
    return dict(arm=A.arm, per_row=per_row, keys=keys, state_codes_aux=state, queue_or_pending=queue, state_plus_queue=state + queue, ledger=LEDGER,
                ledger_minus_measured=LEDGER - (state + queue), other_per_row=other, extra=extra, cuda_slice_delta_bytes=mem1 - mem0, MF=MF,
                note=('Q9: the pending buffer IS the queue storage (gdn187k.carve views of qp/qps/qv/qvs): no tensor is allocated for it'
                      if A.arm == 'Q9' else 'HX: deployed PW-S8 queue'))


def main():
    spec = json.load(open(A.spec)); rows = spec['rows']
    if spec.get('plan'): assert os.path.basename(os.environ['E168_PLAN']) == spec['plan'] + '.pt', ('E-0187: spec plan', spec['plan'], 'env', os.environ['E168_PLAN'])
    assert os.environ.get('E126_LS') == '0', 'E-0187 gen187: run with E126_LS=0 (plain packed engine, no fp32 harness slab)'
    if A.arm == 'Q9':
        import engine98y; engine98y.GS = Q9GS; d170.after = after_q9
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not A.no_graph)
    TE = tok.convert_tokens_to_ids('</think>'); IM = M.IM_END; EOS = tok.eos_token_id
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'[gen187] arm {A.arm} rows {len(rows)} MF {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB need {MF * per / 2 ** 30:.1f} GiB', flush=True)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    t0 = time.time(); info = dict(arm=A.arm)
    with torch.no_grad(), rt.context(), ctx():
        torch.cuda.synchronize(); mem0 = torch.cuda.memory_allocated()
        sl = eng.slice_cls(eng, Tmax)
        torch.cuda.synchronize(); mem1 = torch.cuda.memory_allocated()
        assert all('f32' not in d and 'mode' not in d for d in sl.state['S'].values()), 'E-0187: ls126 slab present'
        info['alloc'] = alloc_report(eng, sl, MF, mem0, mem1); print('[gen187] alloc', json.dumps(info['alloc']), flush=True)
        its = []
        for r, x in enumerate(rows):
            assert x['kind'] == 'Q' and not x.get('actions') and not x.get('sched') and not x.get('arm')
            g = torch.Generator().manual_seed(int(x['seed']))
            it = dict(x=x, ids=list(x['prompt_ids']), cap=x['n_end'], gen=g, ent=[], marg=[], lp=[], stops=(IM, EOS), st=[])
            c1, lg = eng.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r)
            tk = int(smp(lg.view(1, -1), [(it, 0)])[0])
            it['_gen'].append(tk); it['next'] = tk; its.append(it)
        print(f'[gen187] admitted {len(rows)} rows {time.time() - t0:.0f}s', flush=True)
        TT0 = d170.TT.clone()
        if A.arm == 'Q9':
            Q9['ph'] = torch.zeros(MF, dtype=torch.int32, device=eng.dev)
            for j, d in sl.state['S'].items():           # decode-start checkpoint convention: pending storage empty (the join zeroed the queue)
                for k in ('qp', 'qps', 'qv', 'qvs'): assert not bool(d[k][:len(rows)].any()), ('E-0187 Q9: queue storage not empty at decode start', j, k)
        info['phase'] = dict(TT0=TT0[:len(rows)].tolist(), checks=[])
        steps = 0; tl0 = time.time(); last = tl0; ntok = 0; win = []; wt, wtok, wst = tl0, 0, 0
        dump = [] if A.dump_logits else None

        def fin(r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); sl.set_meta(r); it['end'] = True
        for r, it in enumerate(its):
            if len(it['_gen']) >= it['cap'] or int(it['next']) in it['stops']: fin(r)
        while any(it is not None for it in sl.items):
            if A.max_steps and steps >= A.max_steps: break
            live = [r for r in range(MF) if sl.items[r] is not None]
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([sl.items[r]['next'] for r in live], dtype=torch.long)
            lg = eng.step(sl, toks, MF); steps += 1; ntok += len(live)
            if steps in (1, 2, 8, 9, 10, 18, 19, 27):      # frozen phase convention, checked on the device counters
                tt = (d170.TT[:len(rows)] - TT0[:len(rows)]).tolist(); ck = dict(step=steps, dTT=sorted(set(tt)))
                exp_tt = steps // 9 if A.arm == 'Q9' else steps
                if A.arm == 'Q9': ck['ph'] = sorted(set(Q9['ph'][:len(rows)].tolist())); assert ck['ph'] == [steps % 9], ('E-0187 Q9 phase', ck)
                assert ck['dTT'] == [exp_tt], ('E-0187 encode count convention', A.arm, ck)
                info['phase']['checks'].append(ck)
            tk = smp(lg.reshape(MF, -1), [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(MF)])
            if dump is not None:       # gate runs only: per-step log-probs (the generation path itself computes nothing extra, same in both arms)
                lsm = torch.log_softmax(lg.float().reshape(MF, -1), -1); ent = -(lsm.exp() * lsm).sum(-1); dump.append(lsm[:len(rows)].half().cpu())
                chosen = torch.zeros(MF, dtype=torch.long)
                for r in live: chosen[r] = int(tk[r])
                cd = chosen.to(eng.dev); Sx = torch.stack([lsm.gather(1, cd[:, None])[:, 0], lsm[:, TE], lsm[:, IM], ent], 1).cpu().tolist()
            for r in live:
                it = sl.items[r]
                if dump is not None: it['st'].append([round(v, 4) for v in Sx[r]])
                t_ = int(tk[r]); it['_gen'].append(t_); it['next'] = t_
                if len(it['_gen']) >= it['cap'] or t_ in it['stops']: fin(r)
            now = time.time()
            if now - wt >= 60:
                win.append(dict(t=round(now - tl0, 1), sec=round(now - wt, 2), steps=steps - wst, tokens=ntok - wtok, live=len(live), tok_s=round((ntok - wtok) / (now - wt), 1)))
                print(f"[gen187] {now - t0:.0f}s steps {steps} live {len(live)} window {win[-1]['tok_s']} tok/s", flush=True); wt, wtok, wst = now, ntok, steps
        torch.cuda.synchronize(); dec_wall = time.time() - tl0
    wall = time.time() - t0
    with open(A.out, 'w') as f:
        for r, it in enumerate(its):
            x = it['x']; g = it['_gen']
            f.write(json.dumps(dict(rid=x['rid'], group=x['group'], t_b=x['t_b'], after=x['after'], kind=x['kind'], actions=[], sched=[], arm=None, probe=0,
                                    prompt_ids=x['prompt_ids'], seed=x['seed'], n_end=x['n_end'], gen=g, stat_from=0, st=it['st'],
                                    stopped=bool(g) and g[-1] in (IM, EOS), meta=dict(x.get('meta', {}), arm=A.arm))) + '\n')
    if dump is not None: torch.save(dict(lsm=torch.stack(dump, 1), rids=[it['x']['rid'] for it in its], arm=A.arm), A.dump_logits)
    full = [w for w in win if w['live'] >= 0.9 * len(rows)]
    info.update(wall=wall, decode_wall=dec_wall, steps=steps, tokens=ntok, rows=len(rows), MF=MF, Tmax=Tmax, gpu=torch.cuda.get_device_name(),
                tok_s_overall=ntok / dec_wall, steps_s=steps / dec_wall, tok_s_windows=win,
                tok_s_sustained_90live=(sum(w['tokens'] for w in full) / sum(w['sec'] for w in full)) if full else None,
                peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, ls=ls126.STATS, plan=os.environ['E168_PLAN'],
                graph=eng.graph_info if hasattr(eng, 'graph_info') else None, max_steps=A.max_steps)
    json.dump(info, open(A.out + '.info.json', 'w'), default=str)
    print('[gen187] done', json.dumps({k: v for k, v in info.items() if k not in ('tok_s_windows', 'alloc')}, default=str), flush=True)


if __name__ == '__main__': main()
