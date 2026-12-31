# Joint KV + state (2611.38968v1) with its OWN state code + PW (step 367, arm letter B)
Original: E-0054/hybridquant @5032cac. Replaces two rows of departs.md for these runs only.

## Equal to the original now
| what | how it is held |
|---|---|
| state code: asymmetric uniform, scale + zero per group of 128 along d_v, FP32, round to nearest | quant.py's fake_quant imported (sha pinned); grid calls it; engine codes = it bit for bit (test367; at every prompt; looked at during runs) |
| state re-rounded at every token | yes; the matrix that is rounded lacks the 8 newest writes (PW, below) |
| prompt run exact, state coded once at its end | yes (kivi358) |
| one state width, one KV width, picked from a measured loss table | grid367 -> pick367 |

## Still departs
| difference | who chose it | user knows |
|---|---|---|
| PW queue: 8 newest writes in FP8, the oldest folded into the matrix before rounding | user | yes |
| no error feedback | user | yes |
| KV = common code (KIVI + Hadamard + signs, exact window 128); theirs codes each token at once, no window | user | yes |
| widths 8 6 4 3 2 | common menu | yes (step 173) |
| the pick minimises measured loss under a byte cap that counts queue, scales, zeros, window; their memory column is bits x elements only | ours | not told yet |
| scale and zero charged 8 B a row (FP32 both, as held); at 4 B a row a pick can differ (pick367 prints it) | ours | not told yet |
| engine reads the state in FP32 and gives BF16, as every arm; grid as step 356 (FP32; KV rounded once more to BF16) | ours | in tables' notes |
| W4 weights | common | yes |

Lead, 12-31 21:0x: tested against the original running (r4759, test367f.py): PASS, codes = their fake_quant bit for bit at every width. Charged 4 B a row for scale and zero (the user's rule for a group of 128, .25 bit a value), held as FP32 (8 B): in the rival's favour. Needs /SSD/actquant_rloop/E-0187/codeq on the path (3-bit packing).
