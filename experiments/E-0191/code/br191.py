"""br191.py (E-0191 step 1): h / r swap in free generation. One of TWO processes on one GPU; each holds one width plan (E168_PLAN), both run the same rows on the same tokens; the law is mix191.py.
Loop = E-0187 br185.py (free rows only), state step = E-0190 br190.py (RSR, imported, not edited).
usage: br191.py --spec job.json --out OUT --role A|B --init tcp://127.0.0.1:PORT [--no-graph]      (run191.sh starts both; env187.sh; E93_MF = rows)
OUT.jsonl (role A: gen / stopped / closed / meta), OUT.{A,B}.npz (per token, this plan: lp_te, h, lp, ent; flags shared), OUT.{A,B}.info.json"""
import os, sys, json, time, argparse, hashlib
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D0, os.path.join(D0, '..', '..', 'E-0190', 'code')]
import br190 as B9
import torch, numpy as np
import mix191 as MX
BR = B9.BR; ET, EU, EI, EF, H, G98, lib97, M = BR.ET, BR.EU, BR.EI, BR.EF, BR.H, BR.G98, BR.lib97, BR.M


def main():
    p = argparse.ArgumentParser(); [p.add_argument('--' + k, required=True) for k in ('spec', 'out', 'role', 'init')]; p.add_argument('--no-graph', action='store_true'); a = p.parse_args()
    raw = open(a.spec, 'rb').read(); spec = json.loads(raw); rows = spec['rows']; tag = f'[br191 {a.role}]'; pair = MX.Pair('AB'.index(a.role), a.init); pair.same('spec', hashlib.md5(raw).hexdigest())
    assert os.path.basename(os.environ['E168_PLAN']) == spec['plans'][a.role] + '.pt', (a.role, spec['plans'], os.environ['E168_PLAN'])
    MF = EF.MF; assert len(rows) == MF, (len(rows), MF)
    assert all(x['kind'] == 'Q' and not x['hist'] and not x.get('actions') and x['sched'] == [[1, ['rsr']]] for x in rows), 'free RSR rows only'
    B9.install(); model, tok, rt, wck = lib97.load(); att = H.Engine(model).att; label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    TE = tok.convert_tokens_to_ids('</think>'); stops = (M.IM_END, tok.eos_token_id); smp = ET.Sampler('prod'); assert smp.ok and ET.CFG['HOST'], 'the sampler is not the fast prod sampler whose law mix191.warp copies'
    TB = tok.convert_tokens_to_ids('<think>')
    for x in rows: q = x['prompt_ids']; assert TB in q and TE not in q[len(q) - q[::-1].index(TB):], ('the prompt does not open the thinking', x['rid'])
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024; per = EU.bytes_row(eng, Tmax, state); free = torch.cuda.mem_get_info()[0]
    print(f'{tag} plan {spec["plans"][a.role]} rows {MF} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB need {MF * per / 2 ** 30:.1f} GiB (this process)', flush=True)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    mx = MX.Mixer(rows, pair, TE, stops, eng.dev, smp.K, smp.TP); t0 = time.time()
    with torch.no_grad(), rt.context(), ctx():
        sl = eng.slice_cls(eng, Tmax); rid2row = {x['rid']: r for r, x in enumerate(rows)}; lg0 = []; assert len(rid2row) == MF
        for d in sl.state['S'].values(): d['mode'] = d['mode'].clone()
        for r, x in enumerate(rows):
            c1, lg = eng.prefill(list(x['prompt_ids'])); sl.join(r, c1, len(x['prompt_ids'])); del c1; lg0.append(lg.reshape(1, -1).float().clone())
            for d in sl.state['S'].values(): d['mode'][r] = 1
            sl.items[r] = dict(x=x, ids=list(x['prompt_ids']), cap=x['n_end'], stops=stops, _gen=[], ent=[], marg=[], lp=[]); sl.set_meta(r)
        print(f'{tag} admitted {MF} rows {time.time() - t0:.0f}s', flush=True)

        def push(tk, live):
            for r in live:
                it = sl.items[r]; it['_gen'].append(tk[r]); it['next'] = tk[r]
                if mx.ended[r]: sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); sl.set_meta(r)
        live = list(range(MF)); push(mx.step(torch.cat(lg0), live), live); del lg0; steps = 0; tl0 = last = time.time(); wait = 0.
        while any(it is not None for it in sl.items):
            live = [r for r in range(MF) if sl.items[r] is not None]; todo = [(r, ['rsr']) for r in live if len(sl.items[r]['_gen']) == 1]
            if todo: BR.apply185(eng, sl, todo, rid2row, None)
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([sl.items[r]['next'] for r in live])
            push(mx.step(eng.step(sl, toks, MF).reshape(MF, -1), live), live); steps += 1
            now = time.time()
            if now - last > 60: print(f'{tag} {now - t0:.0f}s steps {steps} live {len(live)} closed {int(mx.closed.sum())} {steps / (now - tl0):.2f} steps/s', flush=True); last = now
    mx.check(); wall = time.time() - t0
    for r in list(B9.S.active): B9.retire(r, B9.S.active[r])
    st = np.stack([B9.S.done[r] for r in sorted(B9.S.done)]); w = np.array([B9.S.writes[r] for r in sorted(B9.S.done)]); z = mx.arrays(); pre = (z['flags'] & MX.F_POST) == 0
    np.savez_compressed(f'{a.out}.{a.role}.npz', rids=np.array([x['rid'] for x in rows]), plan=spec['plans'][a.role], **z)
    if a.role == 'A':
        with open(a.out + '.jsonl', 'w') as f:
            for r, x in enumerate(rows): g = mx.gen[r]; f.write(json.dumps(dict(rid=x['rid'], group=x['group'], h_src=x['h_src'], r_src=x['r_src'], plans=spec['plans'], seed=x['seed'], n_end=x['n_end'], prompt_ids=x['prompt_ids'], gen=g, stopped=g[-1] in stops, closed=bool(mx.closed[r]), n_fallback=int((mx.fl[r] & MX.F_FALL > 0).sum()), meta=x['meta'])) + '\n')
    info = dict(role=a.role, plan=os.environ['E168_PLAN'], wall=wall, steps=steps, rows=MF, Tmax=Tmax, tokens=int(z['off'][-1]), closed=int(mx.closed.sum()), stopped=sum(g[-1] in stops for g in mx.gen), history_checks=mx.checks, history_hash=mx.hash.hexdigest(),
                h_draws=int((z['flags'] & MX.F_H > 0).sum()), fallbacks=int((z['flags'] & MX.F_FALL > 0).sum()), mean_h_thinking=float(z['h'][pre].mean()), mean_raw_h_thinking=float(np.exp(z['lp_te'][pre]).mean()), rsr_codes_changed=float((st[..., 0].sum((1, 2)) / (w.clip(1) * st.shape[1] * st.shape[2])).mean()) if len(w) else None,
                gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30, gpu_free_gib=torch.cuda.mem_get_info()[0] / 2 ** 30, graph=getattr(eng, 'graph_info', None))
    json.dump(info, open(f'{a.out}.{a.role}.info.json', 'w'), default=str); print(tag, 'done', json.dumps(info, default=str), flush=True); pair.close()


if __name__ == '__main__': main()
