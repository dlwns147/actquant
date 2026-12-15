# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-15 15:3x KST (previous: archive/RESEARCH.pre1215_1530.md)

## Now
- Method in use: none adopted for D1. Claim to show (D-125): one memory budget shared by KV and recurrent state; the best KV:state split moves with budget and output length; a re-splitting method beats any single fixed split (KIVI, GGA+PW, PM-KVQ, one ratio everywhere).
- Evidence so far (dev, unreviewed): E-0128 p8 — best split ratio 0.9 (2K) -> 3.9 (16K), falls with budget; but the static joint DP front (old fast128 costs, no length schedule) loses to PM-KVQ-style progressive KV at 19/27 matched-memory points. E-0132 p6 — uncapped ceiling 80.8%; quantization loss <= ~2 pt; gap to GGA+PW (+7 @96 MB) is mostly memory running out. Our K3 + head-mixed state cells: beat KIVI @96 (+5..+8 MATH/Zebra) and PM-KVQ, level with GGA+PW.
- Study design now (D-125): no eviction / no hard cap (trend curves); proxy = JSD by 128-token chunked forward through the real cache path; teacher = original bf16 Qwen3.5-4B (/SSD/huggingface/Qwen/Qwen3.5-4B); K and V separate units; state per head group with GGA+PW codec (PW queue on).
- E-0126 p11 (00:1x): packed engine matches vLLM accuracy within noise (max 1.3 SE, A−G gap preserved) but is only 1.2-1.4x faster on 120-item runs (tail, no refill).
- K4 vs K3 (23:3x): at equal state K4 +2.7±1.9 over K3, but at equal memory K3 + 20 MB state beats K4 + 7 MB state by 36.7±3.4 pt -> K3 wins by buying state bytes.
- State-budget curve at K3 (23:1x): our state − GGA+PW: 6 MB tie (both collapse), 7 MB +16.2±2.5, ~9 MB +3.5±1.7, 12 MB −1.0±1.7, ~20 MB +4.6±1.7; 2nd item set +1.7±2.2 (82 MB), +5.4±2.4 (93 MB).
- E-0128 p12 4-seed (21:5x): K3 + our DP state beats K3 + GGA+PW state +3.5±1.7 (82 MB) / +4.6±1.7 (93 MB); at 92 MB it equals KIVI K3/K4 with fp32 state (79.0%) that use 121-137 MB; joint K/V mixing adds nothing.
- E-0128 p12 (21:0x): K3 + our DP state (D) is the best fixed recipe: +5.0±2.4 / +6.7±2.8 pt over K3 + GGA+PW state at 82 / 93 MB, 78.8% vs KIVI K3 fp32-state 75.0% at 29 MB less; static joint K/V mixing ties D (only helps at 72 MB where K3 cannot fit).
- E-0136 p3 (20:3x): state-allocation win replicates on fresh MATH at 7 MB (+16.2±2.9 pt) and 9.09 MB (+4.2±2.3); 12 MB gain not confirmed (+2.2±1.8, 3 seeds); ZebraLogic mostly capped (7 MB +3.3±1.4). No data overlap.
- E-0128 p11 (20:0x): p10's loss was length/peak-memory mismatch; real-length J beats PM-KVQ+GGA-state (+3..+8 pt) but loses to fixed K3 + GGA+PW state at 80 MB (−5.8±2.6), level at 96 -> progressive drop to 2-bit KV hurts.
- E-0136 p2 (18:4x): state-only, same codec/bytes: our DP state beats GGA+PW's rule at 6-9 MB on JSD; accuracy +18.3±3.4 pt at 7 MB, +5.8±2.1 at 12 MB; ties on JSD >= 12 MB. Per-head costs are the recipe (group re-measures are noise).
- E-0128 p10 (18:4x): joint J wins on JSD only at low memory (8K/80 MB +0.17e-3), ties >= 96 MB; accuracy does not confirm (8K/96 +3.8±2.5, 8K/80 −2.1; 2K plans −13 pt because outputs run ~9K tokens, past the plan's design length).
- Running:
  - E-0128 p18: ZebraLogic D vs G vs KIVI + PM-KVQ at D's memory on MATH (gs15 1,2,4,5).
  - E-0126 p11: engine vs vLLM paired accuracy equivalence on K3 + A/G state plans at 7/12 MB (move accuracy runs to the 6K tok/s engine?) (gs15 0,2,7).
- E-0128 p9 (17:3x): joint length schedule wins only at low memory (2K/40 MB +30, 4K/60 MB +22 pt; 8K/90 MB −2.1); PM-KVQ progressive KV better at higher memory; state unit costs mostly noise (65-86% within 2 SE); old bug hit no accuracy cell.
- E-0136 p1 (12-15 16:3x): state-only, 9.09 MB, same codec: our E-0118 DP head allocation beats GGA+PW's own rule (JSD ~6 SE lower, +3.8±2.2 pt); DP on re-measured costs (A2) loses −14.6 -> cost measurement matters; 20/30 MB all tie.
- D3 (packed engine): S20 6,008 / K2S5 6,858 / JK128L16 6,471 tok/s (2 repeats) >= 6,000; K3-LS20 5.0K (fp32 slab halves batch). GPU 7 = speed lane.
- Armed wait: `python3 scripts/watch.py --until 00:40`.
- Open decisions: none.

## Standing
- Goal: CHARTER 1.1 D1 (G-31 b) — joint KV + recurrent-state allocation on Qwen3.5-4B W4 (awqclipstd), beat KIVI g128 / GGA+PW / PM-KVQ at equal measured memory on long output (MATH + ZebraLogic, cap 16K), no long-input loss. D2 paused (D-089). D3 packed engine >= 6,000 tok/s.
- Models: /SSD/huggingface only (moved 12-15).

## Queue
- After E-0128 p9 / E-0136: if the joint schedule beats the best fixed family at matched memory on JSD and accuracy -> method-contest prereg (fresh MATH + ZebraLogic, long-input guardrail, D3 serving); else decision row for the user.
- Closed today (no adoption): λ picks (E-0124), DP static pick (E-0128 p3h, now under bug audit), front ladder (p4), late switch K3-LS20 (E-0132 p3 fresh NO GO), write-merge (C-0166), compact GDN state (E-0134), eviction rule (E-0135 ceiling).

## Recent
- 12-15 user D-117..D-125: joint only, K/V separate, adaptive vs fixed split, chunked proxy, original teacher, no eviction, state-allocation contest. Kit -> 5fc83ee.
- 12-14 E-0118 p1-p7: state plans beat PK at every cap 80-192 MB; long input no loss.
- E-0096 CLOSED (HOLD): hybrid 4B W4 32K MATH: FP 87.5, KV4 77.0, KV3 78.5.
