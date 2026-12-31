# The user's KIVI + Hadamard cache -> our Qwen engine (win179.py, pkv179k.py, attn179k.py) and hybrid harness (hy3xx.py)
Original: search/model/KIVICache.py (KIVIFakeCache; KIVIDynamicCache), search/quant/kivi_utils/new_pack.py fake_quant (md5 8b64bc7a), search/model/kv_rotation.py; KIVI itself: KIVI/models/llama_kivi_original.py. Read 12-31 (agent report, c181).
Way of running meant: prefill with packing off (exact read), decode through the cache, residual_length 128, group 128, K along tokens per channel, V along channels per token, rotation on.
| difference | who chose it | user knows |
|---|---|---|
| prompt READ on coded K, V in pieces of 128 (all Qwen runs 12-28 to 12-31) | inherited (E-0176 chunk169.py) | told 12-31; repaired by kivi355.py |
| random signs D before H | user 12-28 ("kivi + rotation + signs", asked) | yes |
| 3 bit | user (widths 4 3 2) | yes |
| widths fall 4 > 3 > 2 from the codes (middle of two levels, then min / max again) | ours | told 12-31 |
| exact window kept as BF16 of the rotated value | ours | told 12-31 ("very small") not in the table |
| ends stored as BF16 max and min, step made in FP32 | ours | no; measured: error to exact equal to 4 digits (gate355 codes) |
| scores FP32 to the softmax; K mean subtraction (km) left out | user 12-31 16:31 | yes (step 354) |
| token 0 exact in PM-KVQ rows | the paper | yes, 12-31 table of c181 not told apart |
| hybrids: V group = whole head (64 on Tiny-R); static 2, 3 bit blocks made by the 4 > 3 > 2 chain | inherited | static chain: told 12-31 20:1x |
Test: experiments/E-0194/code/gate355.py (prompt read, stored codes at 2 / 4 bit). DECODE tested against the original running, 12-31: refs/kivicache/test.py PASS, 48 cases (BF16, FP32; 4, 3, 2 bit; prompts 127 to 839; 300 single tokens), CPU; not covered: GPU kernels, driver splicing, width lowering, PM-KVQ rows, random signs.

Found by the test, 12-31 (agent):
| difference | who chose it | user knows |
|---|---|---|
| rotation computed in FP32 and stored BF16, stays rotated (original: BF16 at rotating and at turning back) | ours | told 12-31; error 0.994 to 1.001 of the original's |
| step floor max(step, 1e-10) (original: step + 1e-7) | ours | no visible effect |
| in the user's own code: quant_kv_output (no cache) keeps K exact for 128 + (n - 128) % 128 tokens, the cache n % 128; packing=True has no Hadamard rotation | theirs, read not run | told 12-31 |

K mean subtraction (search/ packed cache), 12-31 step 359: not needed once the score is FP32 to the softmax; measured on the real packed cache (km359.py, r4472). search/ not changed: question 6 to the user.
