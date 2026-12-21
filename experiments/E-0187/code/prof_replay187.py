"""Profile replay187.run_chunk on realistic shapes (Qwen3.5-4B GDN: 24 layers x 32 value heads x 16 key heads, K = V = 128, HX1017 widths, all
8 layouts x 5 widths) with a synthetic record (random inputs at realistic a / beta; the codec cost does not depend on the values beyond
codec branch counts). Reports seconds per window step per chunk and the projected cost of the planned replay.
r12: profiles BOTH arithmetic modes (fp32 and --fp64 state / pre-encode arithmetic, codec input fp32) on the same record and chunk and reports
ratio_fp64_over_fp32 (step3.md decision: fp64 if < 2).
usage: prof_replay187.py [--dev cpu|cuda] [--chunk 96] [--steps 4] [--out results/prof_replay187.json]"""
import sys, os, time, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay187 as RP
p = argparse.ArgumentParser(); p.add_argument('--dev', default='cpu'); p.add_argument('--chunk', type=int, default=96); p.add_argument('--steps', type=int, default=4); p.add_argument('--out', default='')
a = p.parse_args(); dev = torch.device(a.dev); torch.manual_seed(0)
NL, H, Hk, K, M, T = 24, 32, 16, 128, 8, a.steps + 1
bits = np.load('/SSD/actquant_rloop/E-0187/code/bytes187_bits.npz')['HX'].reshape(24, 32)
inputs = dict(q=torch.randn(T, NL, Hk, K).bfloat16(), k=torch.randn(T, NL, Hk, K).bfloat16(), v=(torch.randn(T, NL, H, K) * 0.5).bfloat16(),
              g=torch.log(0.9 + 0.099 * torch.rand(T, NL, H)), b=(0.1 + 0.8 * torch.rand(T, NL, H)).bfloat16())
init, layers = {}, {}
for j in range(NL):
    P = torch.randn(M, H, K) * 0.2; Vq = torch.randn(M, H, K) * 0.5
    init[j] = dict(O0=torch.randn(H, K, K) * 0.3, qp=(P / (P.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8), qps=P.abs().amax(-1) / 448,
                   qv=(Vq / (Vq.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8), qvs=Vq.abs().amax(-1) / 448, TT0=1100)
    layers[j] = dict(bits=torch.tensor(bits[j], dtype=torch.int32), w=torch.rand(H, K) + 0.5, l2=True)
R = dict(rid='prof', kind='R', t0=0, T=T, NL=NL, H=H, Hk=Hk, inputs=inputs, init=init, layers=layers, snap={}, snap_heads=torch.zeros(0, 2, dtype=torch.long))
heads = [(j, h) for j in range(NL) for h in range(H)]
cod = RP.Codec(dev)
# a strided chunk (all widths and layers represented)
ch = heads[::max(1, len(heads) // a.chunk)][:a.chunk]
RP.run_chunk(R, None, ch[:8], cod, dev, RP.LAYOUTS, prof=1)            # warm-up (Triton compile / allocator)
RP.run_chunk(R, None, ch[:8], cod, dev, RP.LAYOUTS, prof=1, cdt=torch.float64)
sp = {}
for nm, cdt in (('fp32', torch.float32), ('fp64', torch.float64), ('fp32_rep', torch.float32), ('fp64_rep', torch.float64)):
    if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats()
    sp[nm] = RP.run_chunk(R, None, ch, cod, dev, RP.LAYOUTS, prof=a.steps, cdt=cdt)['_prof_s_per_step']
    if dev.type == 'cuda': sp[nm + '_peak_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
ratio = min(sp['fp64'], sp['fp64_rep']) / min(sp['fp32'], sp['fp32_rep'])
sps = min(sp['fp64'], sp['fp64_rep']) if ratio < 2 else min(sp['fp32'], sp['fp32_rep']); nchunk = -(-768 // a.chunk)
plan = dict(val=55, cal=24, ho=24); steps = 257
est = {k: v * nchunk * steps * sps / 3600 for k, v in plan.items()}
res = dict(dev=str(dev), codec=cod.kind, s_per_step=sp, ratio_fp64_over_fp32=ratio, mode_selected='fp64' if ratio < 2 else 'fp32', chunk=a.chunk, states_per_chunk=a.chunk * len(RP.WIDTHS) * len(RP.LAYOUTS), s_per_step_per_chunk=sps,
           s_per_history_768_heads=sps * nchunk * steps, hours_by_set=est, hours_total=sum(est.values()),
           peak_gib=(torch.cuda.max_memory_allocated() / 2 ** 30) if dev.type == 'cuda' else None, threads=torch.get_num_threads())
print(json.dumps(res, indent=1))
if a.out: json.dump(res, open(a.out, 'w'), indent=1)
