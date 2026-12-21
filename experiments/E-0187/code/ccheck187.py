"""E-0187 CPU compile check of gdn187k._sts7 for the GPU targets (no GPU needed: Triton front end + ptxas), every bit class of the deployed
per-class switches (E126_AUTO), for the three call shapes the runs use: Q9 engine (noq 1, dyn 1, carved, PST 2), Q9 static (noq 1, dyn 0), and the
p = 1 deployed shape (noq 0, dyn 0, enc 1). Catches Triton compile errors (dynamic if / loops / barriers) before a GPU launch.
usage: ccheck187.py [sm ...] (default 89 120)"""
import os, sys, json, torch, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import gdn187k as G7, gdn126s as GS
f, k_ = os.environ['E126_AUTO'].rsplit(':', 1); PER = GS.per_from(json.load(open(f))[k_])
SMS = [int(x) for x in sys.argv[1:]] or [89, 120]
TY = {torch.bfloat16: '*bf16', torch.float32: '*fp32', torch.float16: '*fp16', torch.uint8: '*u8', torch.int32: '*i32', torch.int16: '*i16'}
fn = G7._sts7; names = fn.arg_names; cexp = {p.name for p in fn.params if p.is_constexpr}
res = {}
for sm in SMS:
    tgt = GPUTarget('cuda', sm, 32)
    for c, z in sorted(PER.items()):
        if c in (16, 32): continue
        for shape, kw in (('q9_dyn', dict(NOQ=1, DYN=1, PST=2, ENC=0, QSH=0)), ('q9_static_commit', dict(NOQ=1, DYN=0, PST=2, ENC=1, QSH=0)),
                          ('q9_static_append', dict(NOQ=1, DYN=0, PST=2, ENC=0, QSH=0)), ('p1_deployed', dict(NOQ=0, DYN=0, PST=1, ENC=1, QSH=1))):
            const = dict(SMAX=8, H=32, HK=16, REP=2, K=128, V=128, M=8, L2=1, CB=32, NC=4, BC=c, CHK=0, FQ=z.get('fq', 0), FD=z.get('fd', 0), DX=z.get('dx', 0),
                         WP=z.get('wp', 0), RC=0 if kw['NOQ'] else z.get('rc', 0), MSEL=-1, SP=0, DM=1 if c == 2 else 0, **kw)
            sig = {}
            for n in names:
                if n in cexp: sig[n] = 'constexpr'; continue
                if n in ('NB', 'NA', 'NPEND', 'SLOT', 'LY'): sig[n] = 'i32'
                elif n == 'scale': sig[n] = 'fp32'
                elif n in ('Qp', 'Kp', 'Vp', 'O', 'PK', 'PB'): sig[n] = '*bf16'
                elif n in ('Gp', 'X', 'Wt', 'AUX32', 'QPS', 'QVS', 'PG', 'PRS'): sig[n] = '*fp32'
                elif n == 'Bp': sig[n] = '*bf16'
                elif n in ('CODES', 'QP', 'QV', 'PRC', 'PVC'): sig[n] = '*u8'
                elif n in ('AUX',): sig[n] = '*fp16'
                elif n == 'PVS': sig[n] = '*fp16' if kw['NOQ'] else '*fp32'
                elif n in ('META', 'HL', 'MODE', 'TT', 'SB', 'PHP', 'C32'): sig[n] = '*i32'
                else: raise KeyError(n)
            for n, v in const.items(): sig[n] = 'constexpr'
            try:
                k = triton.compile(ASTSource(fn, sig, const), target=tgt, options=dict(num_warps=z.get('nw', 4), enable_fp_fusion=False))
                res[f'sm{sm}/b{c}/{shape}'] = dict(ok=True, n_regs=getattr(k, 'n_regs', None), shared=k.metadata.shared)
            except Exception as ex:   # noqa: BLE001
                res[f'sm{sm}/b{c}/{shape}'] = dict(ok=False, err=repr(ex)[:600])
            print(f'sm{sm} b{c} {shape}', res[f'sm{sm}/b{c}/{shape}'], flush=True)
print('ALL OK' if all(v['ok'] for v in res.values()) else 'COMPILE FAIL', flush=True)
json.dump(res, open(os.environ.get('CC_OUT', '/tmp/ccheck187.json'), 'w'), indent=1)
