# Areas (user's standing instruction: any field, not only quantization; user 12-20: use Gemini too)
Subject: the recurrent state of Qwen3.5-4B (24 gated-delta layers x 32 heads, each 128 x 128), re-quantized every token with an 8-slot write queue, widths {2,3,4,6,8} per head, at 6,998,368 bytes. Two kinds of proposal are in scope:
1. A benchmark-free cost of a width plan (a scalar or a vector) that picks other widths than GGA's Eq. 8 and orders equal-byte plans better. Accuracy may only judge it, never define or fit it.
2. A change of the storage codec at the same bytes that lets less error build up over thousands of steps, and is hardware-friendly: no dependent chain of matrix-vector products per token; the target is >= 6,000 tok/s on one RTX PRO 6000 (today's engine: about 4,000).

Measured facts to explain or use (E-0168, 930 MATH / 546 Zebra unseen items, two seeds, 7 MB):
- GGA+PW rule 25.4 / 29.1 %; DP over Eq. 8 ("DB7") 53.2 / 66.8; three other equal-byte plans 51.3-55.8 / 65.5-68.6. No benchmark-free forecast ordered these four.
- Answers that finish are 96-98 % right in every plan. The loss is in generations that never stop reasoning before 16,384 tokens (missing: 42-45 % near DB7, 74 % for the GGA+PW rule). The unquantized teacher also runs past 16,384 on 311 of 512 other (harder) problems.
- Squared error summed per head loses the direction; no record yet shows that a vector cost chooses better plans.
- E-0169: storing a rank-1 part of the rounding residual in one queue slot cuts the energy of writes lost in the 2-bit dead band by 44.6 %, and the squared state error by 27 % at step 63 but 8 % at step 511. It needs four dependent matrix-vector products per head per token (+52 % step time). Dropped by its frozen 50 % bar.
Not allowed: stride-1 error costs, costs measured from an all-2-bit base, head groups, eviction, gradient costs, shortening generation.
