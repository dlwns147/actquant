"""E-0098 exec_4 GPU check (about 1 min): seal98.quantize on CUDA vs on CPU (same codes expected) for K = 2, 3, 4, and its CUDA throughput in candidate evaluations / s (the number the A6 cost estimate assumes)."""
import sys, time, torch
import score98 as S8, seal98
sys.path.insert(0, S8.SEALKV_REPO)
from sealkv.codebook import load_codebook
cb = load_codebook().to(torch.float16); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0); ok = True
for K in (2, 3, 4):
    W = (torch.randn(512, 128) * 2).half(); same = bool(torch.equal(seal98.quantize(W.to(dev), cb, K, 128).cpu(), seal98.quantize(W, cb, K, 128))); ok &= same
    n = 65536 if dev == 'cuda' else 512; W = (torch.randn(n, 128) * 2).half().to(dev); seal98.STATS.update(rows=0, cuts=0, redo=0)
    if dev == 'cuda': torch.cuda.synchronize()
    t0 = time.time(); seal98.quantize(W, cb, K, 128).sum().item(); dt = time.time() - t0; ev = (2 * n + seal98.STATS['cuts'] + seal98.STATS['redo']) * 128 * 1024
    print(f'K{K} device {dev} codes_equal_cpu {same} rows/s {n / dt:.0f} evals/s {ev / dt:.2e}', flush=True)
sys.exit(0 if ok else 1)
