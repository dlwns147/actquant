# E-0104 — measurement: how KV quantization (and state compression) turns long-thinking items into caps, delayed finishes and persistent loops, at the same retained positions (CPU re-analysis of rows already decoded)

kind: measurement (no new decoding; D-076 survey gap 1: no paper reports cap / loop rates under KV QUANTIZATION; BreadthKV
changes coverage and precision together; Kitty reports KIVI-2 -41 MATH points without cap counts).
- Units: items x arm from rows already decoded on Qwen3.5-4B W4 awqclipstd, 32K thinking cap, MATH L3-5: E-0096 (fp,
  KV4, KV3, KV2+PACE48; E-0090 200), E-0097 (fp, uniform KV2, knap, grid, knap_long, progressive; 400), E-0098 A0
  (W4 + bf16 KV; 400), and E-0100 (R KV4, K KV3, K2 KV2, S GGA@44 state, Sb bf16 state, S5 GGA+PW state; 400) as they land.
  Every row keeps all positions (no eviction): only precision differs.
- Outcome classes per item and arm (fixed before reading arm labels; thresholds set on fp rows only): finished-correct,
  finished-wrong, delayed finish (finished with length > fp's length x 2 and > fp + 4K), persistent loop (capped and the
  last 4K tokens periodic: n-gram repeat ratio over the threshold set on fp capped rows), capped non-loop.
- Analyses: per arm the class distribution with paired transitions from fp (and from KV4 to KV3 to KV2 at fixed state;
  from fp32 to bf16 / GGA state at fixed KV), loop-onset position distribution, by fp-length bin and level; margins /
  entropies before onset where recorded.
- Predictions (descriptive, recorded first): KV2 moves items mainly fp-correct -> persistent loop, not -> finished-wrong;
  state compression moves items mainly -> delayed finish.
- Budget: CPU only (Slurm cpu queue or gs15 container CPU); < 1 GPU-h if any re-tokenisation is needed.
