# test.py: the user's KIVI + Hadamard cache (imported and run) against our KV code

## Run (CPU, login node; no stubs of modules)
    cd /login2-data/leesangjun/SJ/actquant/rloop/refs/kivicache
    PY=/login2-data/leesangjun/venvs/tf4cpu/bin/python     # tf5cpu's interpreter link was dead on gsai-login-2 (12-31)
    CUDA_VISIBLE_DEVICES= $PY test.py                      # all 48 cases + controls: 5 to 6 min
    # under a 100 s limit, one at a time (load on the node changes the times):
    CUDA_VISIBLE_DEVICES= $PY test.py bf16 4 127 128 129   # [bf16|fp32] [4|3|2] [prompt lengths]
Last line: refs/kivicache PASS | FAIL (exit code 0 | 1); every mismatch is listed as MISMATCH.

## Original
| file (/login2-data/leesangjun/SJ/actquant/search/) | md5 |
|---|---|
| model/KIVICache.py | d9fba32d3835e8c205b1fa97cba4e1fe |
| quant/kivi_utils/new_pack.py | 8b64bc7a0c0578333985a5b18c979ef8 |
| model/kv_rotation.py | dc7d890851bb6c491a639ba4c57f5f41 |

Ours (rloop/experiments/): E-0194/code/kp355/win179.py c176e94d, pkv179k.py a2f29266, ref179.py 810b7c1e; E-0080/code/packed80.py cd331b2c (the repo's copy; the engine reads /SSD/..., not compared).

## Result 12-31: PASS, 48 of 48 cases (BF16, FP32; 4, 3, 2 bit; 8 prompt lengths; 300 decoded tokens), run in parts
- Coded / exact tokens: original, win179, pkv179k, ref179 identical at every state; KIVIDynamicCache codes the same counts.
- win179 = pkv179k = ref179 values, bit for bit; coded values never changed afterwards; prompt read exact.
- Error to the exact values, ours / original: FP32 1.0000-1.0010; BF16 0.9938-0.9949 (4 bit), 0.9984-0.9991 (3), 0.9994-0.9998 (2).
  ||ours - original|| below the original's BF16 vs FP32 difference in every case.
- Exact window: ours is 0.166 % (relative norm) from the true values, the original's is exact (departs.md: BF16 of the rotated value). Not held to the tolerance.
- Controls: window 256 detected (K 128, V 301 of 301 states); coded prompt read detected. Ledger held() = packed store's bytes.

## Seen on the way (not in departs.md)
- BF16: the original rounds x H and (coded) H^T in BF16; ours codes a BF16 x H computed in FP32 and stays rotated: the source of the ratios below 1.
- Step: original divides by step + 1e-7, ours by max(step, 1e-10). No visible effect on this data.
- pkv179k.join raises for V if called with a prompt under 128 tokens (test skips the join there; whether the driver calls it was not checked).
- Code reading only: quant_kv_output (single shot, no cache; model/kivi_utils.py) keeps K exact for 128 + (n - 128) % 128 tokens, the cache n % 128.
  KIVIDynamicCache (packing=True; default is False) packs with Triton kernels that kv_rotation does not patch: no Hadamard there.

## Not covered
GPU (Triton attention kernels, attn179k, captured graph, GPU rounding); the driver's splicing (adapt) and ledger / memory-full logic; width lowering 4 > 3 > 2
(the original has none); PMK rows and KVSIGN = 1; batches of several rows / refill; slot reuse; pieces-of-128 prompt read in BF16 on GPU; real model K, V; recurrent state.
