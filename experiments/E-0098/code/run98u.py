"""E-0098 exec_19 runner on engine98u (= run98t on engine98u): one process, whole item pool, one MF-row slice, continuous refill
(sched98t), Tmax = longest prompt + cap, every E-0100 arm (R K K2 fp32 state; S5 K3S5 K2S5 Sb fused state codec).
MF: E93_MF (default 512). If MF rows do not fit (bytes_row * MF + fixed scratch + margin > free after load), the process re-executes
itself once with E93_MF = the largest multiple of 32 that fits (MF is read at import by engine98f) and records mf_auto.
Rows: engine 'p98u-packed-<arm>'.
usage: E98_KVG=128 python run98u.py --row <arm> --out <dir> --items f1[,f2..] [--n N] [--cap 16384] [--window SEC] [--name n] [--B 0] [--no-rows]"""
import os, sys
os.environ.setdefault('E93_MF', '512')
import engine98u as EU                      # first
import engine98t as ET
import engine98i as EI
import engine98f as EF
import engine98j as EJ
import argparse, json, time
import torch
import hyb93b as H, gen98 as G98, lib97, mathscore as M
import sched98t
from sampler import SEED_BASE
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                              # noqa: F401
from run98t import load_items


def main():
    p = argparse.ArgumentParser(); p.add_argument('--row', required=True); p.add_argument('--out', required=True); p.add_argument('--items', default='')
    p.add_argument('--n', type=int, default=0); p.add_argument('--cap', type=int, default=16384); p.add_argument('--window', type=float, default=0.0)
    p.add_argument('--name', default=''); p.add_argument('--B', type=int, default=0); p.add_argument('--no-rows', action='store_true'); p.add_argument('--no-graph', action='store_true')
    a = p.parse_args()
    its = load_items(a.items or f'{lib97.E90}/results/items/items.json', a.n)
    label, kv_pick, state, entry = G98.resolve(a.row)
    name = a.name or a.row
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{name}.jsonl'; t00 = time.time()
    done = {json.loads(l)['id'] for l in open(fn)} if (os.path.exists(fn) and not a.no_rows) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: return
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=not a.no_graph)
    smp = ET.Sampler('prod')
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in todo]
    Tmax = ((max(len(i['ids']) for i in items) + a.cap + 16 + 1023) // 1024) * 1024
    per = EU.bytes_row(eng, Tmax, state)
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    free = torch.cuda.mem_get_info()[0]; margin = float(os.environ.get('E98T_MARGIN', '8')) * 2 ** 30; scr = EU.scratch_bytes(eng)
    fit = int((free - margin - scr) / per)
    if fit < min(EF.MF, len(items)) and not os.environ.get('E98U_REEXEC'):
        mf = max(32, fit // 32 * 32)
        print(f'[p98u-{name}] MF {EF.MF} does not fit (per_row {per / 2 ** 20:.0f} MiB, free {free / 2 ** 30:.1f} GiB, scratch {scr / 2 ** 30:.2f} GiB, fit {fit}) -> re-exec at MF {mf}', flush=True)
        os.environ.update(E93_MF=str(mf), E98U_REEXEC=str(EF.MF)); os.execv(sys.executable, [sys.executable] + sys.argv)
    B = a.B or max(8, min(EF.MF, fit // 8 * 8))
    B = min(B, len(items), EF.MF)

    def on_done(it):
        if a.no_rows: return
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='p98u-packed-' + a.row, arm=name, path='packed', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap,
                    n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                    ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=B, MF=EF.MF, Tmax=Tmax, e98u=1, kvg=EJ.KVG)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[p98u-{name}] kvg {EJ.KVG} kv {label} state {state} MF {EF.MF} (asked {os.environ.get("E98U_REEXEC", EF.MF)}) B {B} Tmax {Tmax} per_row {per / 2 ** 20:.1f} MiB '
          f'scratch {scr / 2 ** 30:.2f} GiB free {free / 2 ** 30:.1f} GiB graph {eng.use_graph} conf {EU.INFO} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx():
        res = sched98t.run(eng, items, B, Tmax, smp, on_done=on_done, window=a.window,
                           log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    rec = dict(arm=name, kv=label, state=str(state), cap=a.cap, n=len(todo), MF=EF.MF, mf_asked=int(os.environ.get('E98U_REEXEC', EF.MF)), B=B, Tmax=Tmax, window=a.window,
               graph=eng.graph_info, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, per_row_mib=per / 2 ** 20, scratch_gib=scr / 2 ** 30, e98i=eng.e98i,
               kvg=EJ.KVG, gpu=torch.cuda.get_device_name(), **res)
    open(f'{a.out}/timing_{name}.jsonl', 'a').write(json.dumps(rec, default=str) + '\n')
    print(f'[p98u-{name}] finished {res["wall"]:.0f}s {res["tok"]} tok {res["tok_per_s"]:.0f} tok/s MF {EF.MF} B {B} peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()
