# S2: coding a state that is rewritten at every step while its width falls

Survey date 2027-01-02. "[read]" = arXiv HTML opened (WebFetch extract, long pages only to about 100k characters). "[snippet]" = search result only; do not rest on it. Known-list papers are not repeated.

Byte yardstick, one 128x128 head: 8 bit 16 KiB, 4 bit 8, 3 bit 6, 2 bit 4 KiB (without scales). Eight waiting (k,v) pairs at 16 bit would be 4 KiB, as large as the 2-bit state.

Bottom line: in what I found, no work codes a recurrent state under a byte limit that falls during one generation. The new state works fix rank or width, or adapt rank by an error threshold.

## 1. New recurrent-state works

- **Plane**, https://arxiv.org/html/2612.02307v1 (2026) [read]. S = C E' + B U'. E is a calibrated shared value basis (13), B U' an adaptive rank-8 residual. C and B are INT8 with FP32 scales, re-rounded at every write. Small updates: re-rounded like any INT8 value; I saw no error carry; a new direction is dropped only below a tiny residual norm. Width and rank fixed. Bytes: about 1.89 MiB per request plus 0.61 MiB shared on Qwen3.5-2B, against 144 MiB dense FP32; U is FP32 and is the largest part. For us: a shared value basis removes bytes that a dense code spends per request.
- **ReBasis**, https://arxiv.org/html/2612.27979 (2026) [read]. S ~ U M with rank r. Each write expands to r+1 exactly, then the smallest-energy direction of M M' is rotated out; squared loss = that eigenvalue. A small update survives only if its direction holds energy: the rule is by energy, not by use. FP32, rank fixed (r=15 Qwen, r=7 Nemotron). Stored 25% of dense FP32 (= dense 8 bit in bytes). No quantization, no rank change over time.
- **SEED**, https://arxiv.org/html/2611.06084 (2026) [read]. S ~ a vbar' + U V'. vbar (mean value direction) is a per-head constant shared by all requests, a is per request. Writes are appended exactly; every W writes (16 or 32) the content is truncated to rank R. Small updates are never rounded between truncations. With fp8 factors rounded only at truncation they report less drift than a dense fp8 state rounded every token; the shallow state in fp32 drifts 0.0070 vs 0.0745 nats for dense fp8 (Nemotron-3.5-Super). Error bound eps/(1-g^W) (open loop). Bytes, my arithmetic at R=W=16, fp8: 6.1 KiB before truncation, i.e. slightly above dense 3 bit.
- **SinkState**, https://arxiv.org/html/2611.14246v1 (2026) [read]. SVD factors; drops sigma < eps*sigma_0; new writes appended, recompacted every 8 tokens. FP32, falls back to dense above rank 64. Rank follows the state, not a byte limit.
- **SPARE**, https://arxiv.org/html/2611.07552v1 (2026) [read]. S ~ C P', P fixed from calibration keys; C follows the delta rule with write-gain compensation 1/||P'k||^2. Key parts outside P are lost. FP32, rank fixed.
- **SketchSSM**, https://arxiv.org/html/2609.33051v2 (2026) [read]. Reads a sketch, writes the full state. Saves traffic only; adds bytes. Not a memory method.
- **LinQuant**, https://arxiv.org/html/2610.39418 (2026) [read]. Exact changes of basis and gate absorptions (rotate, rescale, split decay) applied before quantizing recurrence operands at INT8/INT6. No extra state bytes of note; fixed width; the extract shows nothing on stalled writes.
- **Why GDN survives NVFP4**, https://arxiv.org/html/2609.04098v1 (2026) [read]. The delta write erases old error along the current key; a 1% state impulse falls to 1/e in 80 to 1,382 steps; full 4-bit state error stays about 12 to 13% from token 256 to 32K. One model, nothing below 4 bit. For us: error does not pile up without bound; loss of each new small write is a separate matter.

## 2. Small updates in low-precision storage (training, adaptive filters)

Basic law: round-to-nearest leaves the code unchanged when |d| < step/2. Step grows about 4x to 8x from 4 to 2 bit on the same range.

- **Quantized optimizer states**, https://arxiv.org/html/2603.16731 (2026) [read]. EMA rounded back at every step stalls; effective decay 1-beta_eff = (1-beta)(1-P_stall). Stochastic rounding lowers but does not remove it; periodic reset helps more. No extra bytes. A reset has no analogue for a state that is the memory itself.
- **Lost updates vs rounding policy**, https://arxiv.org/html/2607.09800 (2026) [read]. On a short fine-tune, nearest rounding beat both stochastic rounding and FP32 although the share of lost updates was predicted well. Counting lost updates does not choose a code. Same shape as our KL result.
- **HALP / bit centering**, https://arxiv.org/html/1803.03383 (2018) [read]. Keep a high-precision centre, code only the offset: w = c + z, step of z = ||g||/(mu(2^(b-1)-1)). The step shrinks with what is left to represent. Cost: one full-precision copy. Proofs need convexity; not our case.
- **Kahan / high-low accumulators** [snippet: https://arxiv.org/pdf/2010.06192 ; https://arxiv.org/pdf/1810.05486]. A second word keeps the rounding remainder; doubles storage. This is our "signed error held over time" (tried, no gain) with more bytes.
- **Finite-precision LMS stalling** [snippet: https://arxiv.org/pdf/1807.07395]. Taps stop when the update is under half an LSB; dither is the classic remedy (tried here, no gain).

## 3. Control, filtering, embedded codes, sketching

- **Zooming quantizers** [snippet: https://people.eng.unimelb.edu.au/dnesic/liberzon-nesic-2007.pdf]. Range shrinks or grows from the quantized values alone, so no side bytes. Designed to stabilize, not to keep content. Per-write rescaling already does the range part.
- **Data-rate theorem over time-varying channels**, Minero et al. 2009, https://mural.maynoothuniversity.ie/14422 [snippet; PDF not readable]. Concerns unstable modes and changing rate. A decaying, erasing state is stable, so no minimum rate applies: I infer the theory gives no design rule here.
- **Quantized Kalman / RLS** [snippet: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11478953/]. Square-root forms protect a covariance matrix. The GDN state has no covariance; nothing transfers that I can see.
- **Embedded / successively refinable codes**: Drop-by-Drop https://arxiv.org/html/2606.12876 [read]; Any-Rate https://arxiv.org/html/2611.34402v1 [read, part]. Lower width = read a prefix of the stored bits; nesting costs some quality (Any-Rate table: about 0 to 5.5 dB depending on ladder and mode weights). For a state rewritten at every write this buys nothing: the next write re-codes it anyway, and one extra rounding at the fall is small beside per-write rounding. Embedded codes matter for KV units (contribution 1), not here.
- **Robust Frequent Directions**, https://arxiv.org/html/1705.05067 (2017) [read]. Sketch + alpha I, alpha accumulating half of each discarded sigma_m^2; halves the FD bound for the covariance A'A. It assumes a PSD second moment; our signed, decaying, erasing S is not one. No direct use.

## 4. Answer to the two questions

| family | small net updates | at a width fall | extra bytes |
|---|---|---|---|
| dense code every write (Plane C,B) | stall below half step | re-round once | scales |
| exact buffer then truncate (SEED, SinkState) | kept until truncation, then energy rule | not treated | buffer, factors |
| online basis (ReBasis, SPARE) | kept only inside the basis | not treated | basis |
| stochastic rounding | kept on average, adds noise | not treated | none |
| accumulator / centre + offset | kept | not treated | second copy |
| embedded code | unchanged problem | drop bits free | nesting loss |

## GAPS

**G1. The sink takes range that a falling width cannot afford.**
Gap: SEED isolates the sink to lower rank, not to shrink the step of a dense packed b-bit code. At 4/3/2 bit we lose 47/62/66% of each step's net change in slow heads; a larger step means more loss.
Hypothesis (could be false): in slow heads at low width, much of the scale is set by the value-mean direction vbar, so taking it out shrinks the step and recovers writes.
Equation: S_t ~ a_t vbar' + Q_b(S_t - a_t vbar'), a_t = S_t vbar/||vbar||^2, vbar a fixed per-head constant (+256 B per head at 16 bit, about 6% of the 2-bit state).
Kill test: on recorded states, range(S - a vbar') / range(S) per head; if above about 0.8 in the slow heads, drop it. No new generation needed.
Against: "more scale fits" and "kept grids" gave nothing; a Hadamard-rotated codec may already spread the sink; lowering state width already costs no answers in Qwen3.5-4B, so the gain can show only in Falcon or as bytes.

**G2. No test separates attenuation from noise in a state code.**
Gap: the works above report norms, perplexity or lost-update counts. Our KL prefers once-in-9 coding (half the KL) yet it gives 7 points fewer right answers; 2607.09800 shows the same kind of failure in training.
Hypothesis: answers follow the gain with which a written pair is still readable H writes later (a deterministic shrink), not the total error.
Equation (Bussgang split per write direction): q'S_coded(t+H) = g_H q'S_exact(t+H) + n; compare codes by g_H of slow heads before n.
Kill test: replay recorded write streams, compute g_H for the two known codes under the falling schedule; if once-in-9 does not have the lower g_H (or the ordering flips across H), drop it.
Against: every closeness-type score so far failed; stochastic rounding (g near 1) is published and gives back only half in Falcon; signed error carry gave nothing. Value is as a diagnostic for a code, not as a new score for contribution 1.

**G3. Waiting writes are stored bytes outside the width decision.**
Gap: SEED, SinkState and buffered schemes count the buffer but keep it at FP32/FP16 (SEED also fp8 at truncation); none lowers it as the limit tightens. Eight 16-bit pairs = 4 KiB = the whole 2-bit state. These are written once and read until flush, so the stalling law does not apply to them.
Hypothesis: 8-bit (or 4-bit rotated) waiting pairs lose no answers; the freed 2 to 3 KiB per head delays the end of text.
Equation: S_read = Q_b(S) + sum_(j<=8) Q_c(k_j) Q_c(d_j)', c < 16, flushed into Q_b.
Kill test: one arm with c = 8 against the current buffer, same schedule; any loss kills it. First check what precision the buffer has now; if already packed at 8 bit, this gap is mostly gone.
Against: it is a byte saving, not a new principle; "ends sooner/later" alone must not be the score; at .50 memory the saving may not change how many texts finish unless state bytes are a real share of the total.

Not gaps (nobody would miss them): embedded codes for the state; time-varying-rate control theory; Frequent Directions; Kahan compensation (already tried in effect).
