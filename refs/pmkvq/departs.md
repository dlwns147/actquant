# PM-KVQ (2505.18610v2) -> arms N, A, H, I
| difference | who chose it | user knows |
|---|---|---|
| no sensitivity, no integer program: every layer ends at 2 bit and falls at the same token | inherited (E-0198 joint140h.py) | told 12-31; the plan said otherwise. No effect at .50, .60 (nothing could end at 3 bit) |
| K scale left out in every arm | user 12-31 16:4x | yes; with min / max per channel the codes do not change |
| widths 4 > 3 > 2 (paper 16 > 8 > 4 > 2) | user | yes |
| narrowing by middle of two levels + new min / max (paper: exact right shift, only for halved widths) | ours | told 12-31 |
| KV code, groups, window = the common code | user | yes |
