"""E-0098 exec_16 runner on engine98t (throughput engine): one process, the whole item pool, one MF-row slice (E93_MF up to 512),
Tmax = longest prompt + cap (not the fixed 34,304), B = the largest number of rows <= MF that fits (packed98j formula: KV arenas + rings
+ 0.05 GiB GDN state per row + packed state bytes; margin E98T_MARGIN GiB, default 8), continuous refill (sched98t), optional window.
Arms: E-0100 arms100 (R = K4 = U4, K = U3, K2 = U2, S5 = U4 + S2_GGA_PW, K2S5 = U2 + S2_GGA_PW, ...). Same item prompts, seeds and
sampler constants as run100j (engine98t.Sampler = engine98i's, host path only). Rows: engine 'p98t-packed-<arm>'.
usage: E98_KVG=128 E93_MF=512 python run98t.py --row <arm> --out <dir> --items f1[,f2..] [--n N] [--cap 16384] [--window SEC] [--name n] [--B 0]
       [--no-rows] (bench: no per-item jsonl)."""
import os
os.environ.setdefault('E93_MF', '512')
import engine98t as ET                      # first (engine98j -> engine98i -> engine98f sets MF before hyb93b)
import engine98i as EI
import engine98f as EF
import engine98j as EJ
import argparse, json, sys, time
import torch
import hyb93b as H, packed98 as P, gen98 as G98, lib97, mathscore as M
import sched98t
from sampler import SEED_BASE
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                              # noqa: F401  patches gen98.resolve with E-0100's arms


def load_items(spec, n):
    its, seen = [], set()
    for f in spec.split(','):
        for x in json.load(open(f)):
            if x['id'] in seen: continue
            seen.add(x['id']); its.append(x)
    return its[:n] if n else its


def main():
    p = argparse.ArgumentParser(); p.add_argument('--row', required=True); p.add_argument('--out', required=True); p.add_argument('--items', default='')
    p.add_argument('--n', type=int, default=0); p.add_argument('--cap', type=int, default=16384); p.add_argument('--window', type=float, default=0.0)
    p.add_argument('--name', default=''); p.add_argument('--B', type=int, default=0); p.add_argument('--no-rows', action='store_true'); p.add_argument('--no-graph', action='store_true')
    a = p.parse_args()
    its = load_items(a.items or f'{lib97.E90}/results/items/items.json', a.n)
    label, kv_pick, state, entry = G98.resolve(a.row)
    name = a.name or a.row
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{name}.jsonl'; t00 = time.time()
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    smp = ET.Sampler('prod')
    done = {json.loads(l)['id'] for l in open(fn)} if (os.path.exists(fn) and not a.no_rows) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: return
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in todo]
    Tmax = ((max(len(i['ids']) for i in items) + a.cap + 16 + 1023) // 1024) * 1024
    sb = eng.state_store.bytes_per_seq() if hasattr(eng.state_store, 'bytes_per_seq') else 0
    if sb: eng.state_store.slices = []
    free = torch.cuda.mem_get_info()[0]; per = P.seq_bytes(eng, P.up(Tmax, 1024)) + 0.05 * 2 ** 30 + sb
    margin = float(os.environ.get('E98T_MARGIN', '8')) * 2 ** 30
    B = a.B or max(8, min(EF.MF, int((free - margin) / per) // 8 * 8))
    B = min(B, len(items), EF.MF)

    def on_done(it):
        if a.no_rows: return
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='p98t-packed-' + a.row, arm=name, path='packed', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap,
                    n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                    ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=B, MF=EF.MF, Tmax=Tmax, e98t=1, kvg=EJ.KVG)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[p98t-{name}] kvg {EJ.KVG} kv {label} state {state} MF {EF.MF} B {B} Tmax {Tmax} per_row {per / 2 ** 20:.0f} MiB free {free / 2 ** 30:.1f} GiB '
          f'graph {eng.use_graph} conf {ET.CFG} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx():
        res = sched98t.run(eng, items, B, Tmax, smp, on_done=on_done, window=a.window,
                           log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    rec = dict(arm=name, kv=label, state=str(state), cap=a.cap, n=len(todo), MF=EF.MF, B=B, Tmax=Tmax, window=a.window, graph=eng.graph_info,
               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, per_row_mib=per / 2 ** 20, e98i=eng.e98i, kvg=EJ.KVG, gpu=torch.cuda.get_device_name(), **res)
    open(f'{a.out}/timing_{name}.jsonl', 'a').write(json.dumps(rec, default=str) + '\n')
    print(f'[p98t-{name}] finished {res["wall"]:.0f}s {res["tok"]} tok {res["tok_per_s"]:.0f} tok/s B {B} peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()
