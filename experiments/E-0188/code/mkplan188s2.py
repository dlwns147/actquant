"""E-0188 step 2: plan files + CPU prediction of the RUNTIME bytes (container, CPU only; env: E-0098 env.sh + code/env188.sh, CUDA hidden).
Writes /SSD/actquant_rloop/E-0188/plans/{DPF,DPR}.pt = E-0183 HX1017.pt with the widths of code/alloc188s2_bits.npz replaced (second
element w unchanged; as E-0187 mkplan187), and plans/plans188s2.json. For each plan (HX1017 included) it builds the engine's own per-layer
layout class (gdn126.Lay = the class engine98y installs as state98f.Layout, the one FastStore allocates from) on the CPU and predicts the
per-row runtime bytes: packed state = sum over heads (nb uint8 codes + 2 na fp16 aux) and the PW-S8 queue (qp/qv uint8 [8, H, K],
qps/qvs fp32 [8, H] per layer); the sidecar (hook188s2 packed int8 [H, K, 4] + fp16 [H, 1, 4] per layer). Checks: HX1017.pt widths ==
the ledger input bits_HX1017.npy; widths of each written plan == the npz; runtime(HX1017) == 6,997,760 (E-0187 gate r10: ledger - its 96 B
constant); runtime(plan) == ledger(plan) - 96 for every plan; DPR state+queue + sidecar <= runtime(HX1017). The GPU jobs re-measure every
tensor of the built slice (br188s2.alloc_report) and abort unless they equal these predictions.
usage: mkplan188s2.py BITS.npz OUT.json"""
import sys, os, json, copy, hashlib
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import alloc187 as A
import gdn126 as G

P = '/SSD/actquant_rloop/E-0188/plans'; SRC = '/SSD/actquant_rloop/E-0183/plans/HX1017.pt'
NL, H, K, M = 24, 32, 128, 4
SC = NL * H * (K * M + 2 * M)


def sha(b): return hashlib.sha256(np.asarray(b, dtype=np.int64).tobytes()).hexdigest()[:16]


def runtime(tm):
    ks = sorted(tm['plan']); st = 0
    for k in ks:
        bits, w = tm['plan'][k]
        L = G.Lay(bits, w, 'cpu')
        st += sum(nb + 2 * na for (b, co, ao, nb, na) in L.heads)
    q = NL * (8 * H * K + 8 * H * 4 + 8 * H * K + 8 * H * 4)
    return st, q


def main():
    bits = np.load(sys.argv[1]); out = {}
    tm = torch.load(SRC, map_location='cpu', weights_only=False); ks = sorted(tm['plan'])
    hx = np.concatenate([tm['plan'][k][0].numpy() for k in ks]).astype(int)
    assert (hx == A.HX).all() and (hx == bits['HX']).all(), 'HX1017.pt widths != ledger input'
    os.makedirs(P, exist_ok=True)
    st, q = runtime(tm); hx_rt = st + q
    assert hx_rt == A.BUDGET - 96 == 6997760, (hx_rt, A.BUDGET)
    out['HX1017'] = dict(file=SRC, sha256=hashlib.sha256(open(SRC, 'rb').read()).hexdigest(), bits_sha=sha(hx), ledger=A.by(hx), state=st, queue=q,
                         state_plus_queue=hx_rt, sidecar=0, runtime_total=hx_rt)
    for nm in ('DPF', 'DPR'):
        b = bits[nm].astype(int); e = copy.deepcopy(tm)
        for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
        f = f'{P}/{nm}.pt'; torch.save(e, f)
        chk = torch.load(f, map_location='cpu', weights_only=False)
        assert (np.concatenate([chk['plan'][k][0].numpy() for k in ks]).astype(int) == b).all()
        st, q = runtime(chk); sc = SC if nm == 'DPR' else 0
        assert st + q == A.by(b) - 96, (nm, st + q, A.by(b))
        out[nm] = dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), bits_sha=sha(b), ledger=A.by(b), state=st, queue=q,
                       state_plus_queue=st + q, sidecar=sc, runtime_total=st + q + sc, vs_HX1017_runtime=st + q + sc - hx_rt,
                       heads_vs_HX=int((b != hx).sum()))
        assert st + q + sc <= hx_rt, (nm, st + q + sc, hx_rt)
    out['sidecar_per_row'] = SC
    json.dump(out, open(sys.argv[2], 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__': main()
