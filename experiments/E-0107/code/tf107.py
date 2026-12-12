"""E-0107 teacher-forced length-resolved screen on engine98j (KV g128). One arm per process.
usage: E98I_ANYCAP=1 E98_KVG=128 E93_MF=128 python tf107.py --arm A0|R|K|K2|S5|Sb|K3S5|K2S5 --out <results dir> [--nitems N] [--maxtok T] [--B 128] [--tag t]
Traces: E-0100 raw98g R-arm rows (R_e90 + R_new200: W4 + KV4 g32 + fp32 state generations, the model's own text), gen_ids truncated to --maxtok (16384).
Every token is forced through engine.run's choose() hook (as E-0098 acc13): the engine runs its normal one-token decode with the arm's KV / state codec;
the step that predicts token n scores log p_arm(gen[n]) and the returned token is gen[n]. Item caps = its forced length, stops = IM_END.
Output  <out>/tf/<arm>/<safe id>.npz: lp = log p of the forced token (float32, per position)
        A0  (the reference pass): also topi int32 [n,64], topl float32 [n,64] = A0's 64 most likely tokens and their log p (full-vocab normalised)
        other arms: kl = TRUNCATED KL(A0||arm) = sum over A0's top-64 of p0 (log p0 - log q); cov = A0 mass in the top-64 (cov < 1: the tail is ignored, so kl is a
        lower bound of the full KL); dnll = -(lp - lp_A0) is derived offline from the stored lps.
--ref <dir> (default <out>/tf/A0) is read for the non-A0 arms; with --arm A0 and an existing ref dir the pass is written to tf/A0<tag> and compared (self-check)."""
import os, sys, json, time, argparse
E = '/SSD/actquant_rloop/work/rloop/experiments'
for p in (f'{E}/E-0098/code', f'{E}/E-0100/code'): sys.path.insert(0, p)
import packed98j as PJ                      # first: engine98j before hyb93b
import engine98i as EI
import engine98f as EF
import numpy as np
import torch
import hyb93b as H, packed98 as P, gen98 as G98, lib97, mathscore as M
import arms100                              # patches gen98.resolve with the E-0100 arms (R K K2 S5 Sb K3S5 K2S5 ...)

NTOP = 64
RAW = '/SSD/actquant_rloop/E-0100/raw98g'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--out', required=True); p.add_argument('--nitems', type=int, default=0)
    p.add_argument('--maxtok', type=int, default=16384); p.add_argument('--B', type=int, default=128); p.add_argument('--tag', default=''); p.add_argument('--ref', default='')
    p.add_argument('--raw', default=RAW); p.add_argument('--ids', default='')
    a = p.parse_args()
    arm = a.arm; name = arm + a.tag
    odir = f'{a.out}/tf/{name}'; os.makedirs(odir, exist_ok=True)
    refdir = a.ref or f'{a.out}/tf/A0'
    # the reference pass is arm A0 written to tf/A0 (no tag); anything else (incl. A0 with a tag = self-check) compares against refdir
    is_ref = (name == 'A0')
    safe = lambda i: i.replace('|', '_')
    # ------------------------------------------------------------------ items
    its = {}
    for fn in (f'{lib97.E90}/results/items/items.json', f'{E}/E-0097/results/items/new200.json'):
        for x in json.load(open(fn)): its[x['id']] = x
    rows = []
    for part in ('e90', 'new200'):
        for l in open(f'{a.raw}/R_{part}.jsonl'):
            r = json.loads(l); rows.append(dict(id=r['id'], gen=r['gen_ids'][:a.maxtok], prompt_len=r['prompt_len'], full_n=r['n_tokens']))
    if a.ids: keep = set(json.load(open(a.ids))); rows = [r for r in rows if r['id'] in keep]
    rows.sort(key=lambda r: (-len(r['gen']), r['id']))                       # longest first: no tail waste
    if a.nitems: rows = rows[::max(1, len(rows) // a.nitems)][:a.nitems]      # smoke: spread over lengths
    done = {safe(r['id']) for r in rows if os.path.exists(f'{odir}/{safe(r["id"])}.npz')}
    todo = [r for r in rows if safe(r['id']) not in done]
    print(f'[tf107 {name}] items {len(rows)} todo {len(todo)} tokens {sum(len(r["gen"]) for r in todo)}', flush=True)
    if not todo: return
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    if arm == 'A0': label, kv_pick, state = 'U16', None, None
    else: label, kv_pick, state, _ = G98.resolve(arm, None)
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=True)
    items = []
    for r in todo:
        x = its[r['id']]
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        assert len(ids) == r['prompt_len'], (r['id'], len(ids), r['prompt_len'])
        items.append(dict(ids=ids, cap=len(r['gen']), key=r['id'], gold=torch.tensor(r['gen'], dtype=torch.long), stops=(M.IM_END,), lp=[], kl=[], cov=[], ti=[], tl=[]))
    Tmax = ((max(len(i['ids']) + i['cap'] for i in items) + 16 + 511) // 512) * 512
    B = min(a.B, len(items))
    REF = {}                                                                  # key -> (lp, topi, topl) of A0, loaded at the first step of the item

    def ref_of(it):
        k = it['key']
        if k not in REF:
            z = np.load(f'{refdir}/{safe(k)}.npz'); REF[k] = (z['lp'], torch.from_numpy(z['topi']), torch.from_numpy(z['topl']))
        return REF[k]

    def choose(lg, rows_):
        act = [(r, x) for r, x in enumerate(rows_) if x is not None]
        n_rows = lg.shape[0]
        gold = torch.zeros(n_rows, dtype=torch.long)
        for r, (it, n) in act: gold[r] = it['gold'][n]
        g = gold.to(lg.device)
        lgf = lg.float(); lse = torch.logsumexp(lgf, -1)
        lp = (lgf.gather(1, g[:, None])[:, 0] - lse)
        if is_ref:
            tl_, ti_ = torch.topk(lgf, NTOP, -1); tl_ = tl_ - lse[:, None]
            lp_c, ti_c, tl_c = lp.cpu().numpy(), ti_.cpu(), tl_.cpu()
            for r, (it, n) in act: it['lp'].append(float(lp_c[r])); it['ti'].append(ti_c[r].int()); it['tl'].append(tl_c[r])
        else:
            ids = torch.zeros(n_rows, NTOP, dtype=torch.long); l0 = torch.full((n_rows, NTOP), -1e4)
            for r, (it, n) in act:
                _, ti0, tl0 = ref_of(it); ids[r] = ti0[n].long(); l0[r] = tl0[n]
            ids = ids.to(lg.device); l0 = l0.to(lg.device)
            lq = lgf.gather(1, ids) - lse[:, None]
            p0 = l0.exp(); kl = (p0 * (l0 - lq)).sum(-1); cov = p0.sum(-1)
            lp_c, kl_c, cov_c = lp.cpu().numpy(), kl.cpu().numpy(), cov.cpu().numpy()
            for r, (it, n) in act: it['lp'].append(float(lp_c[r])); it['kl'].append(float(kl_c[r])); it['cov'].append(float(cov_c[r]))
        return [int(gold[r]) if r < n_rows else 0 for r in range(n_rows)]

    def on_done(it):
        k = it['key']; n = len(it['lp']); assert n == it['cap'] == len(it['_gen']), (k, n, it['cap'], len(it['_gen']))
        assert it['_gen'] == it['gold'].tolist()
        d = dict(lp=np.array(it['lp'], dtype=np.float32))
        if is_ref: d.update(topi=torch.stack(it['ti']).numpy().astype(np.int32), topl=torch.stack(it['tl']).numpy().astype(np.float32))
        else: d.update(kl=np.array(it['kl'], dtype=np.float32), cov=np.array(it['cov'], dtype=np.float32)); REF.pop(k, None)
        np.savez(f'{odir}/{safe(k)}.tmp.npz', **d); os.replace(f'{odir}/{safe(k)}.tmp.npz', f'{odir}/{safe(k)}.npz')
        for f in ('lp', 'kl', 'cov', 'ti', 'tl'): it[f] = []

    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[tf107 {name}] kvg {PJ.EJ.KVG} kv {label} state {state} B {B} Tmax {Tmax} graph {eng.use_graph} ready {tg - 0:.0f}', flush=True)
    t0 = time.time()
    with torch.no_grad(), rt.context(), ctx():
        res = eng.run(items, B, Tmax, choose, on_done=on_done, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    sec = time.time() - t0; ntok = sum(len(i['_gen']) for i in items)
    rec = dict(arm=name, kv=label, state=str(state), n=len(items), tokens=ntok, B=B, Tmax=Tmax, calls=res['calls'], sec=sec, tok_per_s=ntok / sec,
               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kvg=PJ.EJ.KVG, gpu=torch.cuda.get_device_name())
    open(f'{a.out}/timing_{name}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[tf107 {name}] finished {sec:.0f}s {ntok / sec:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()
