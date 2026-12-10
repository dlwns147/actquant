# Q-035 ranking guard (m 4,096; 8 traces x 6 components)

```
{
 "threshold": 0.002,
 "n_traces": 8,
 "n_pairs_tested": 4,
 "n_pairs_disagree": 0,
 "PASS": true,
 "check_error": {
  "max_abs_q_offset": 0.0010076380293982667,
  "median_abs_q_offset": 0.0002862078942005913
 },
 "median_abs_dnll_scorer": 0.0002866265377190671,
 "median_abs_dnll_decode": 0.0011266424439860942,
 "n_pairs_all": 120,
 "max_abs_dec_pair_diff": 0.00285086839337588,
 "all_pairs_sign_agree": "91/120",
 "n_traces_rank_identical": 0
}
```

| trace | a | b | decode diff | scorer diff | agree |
|---|---|---|---|---|---|
| 23 | K L22 b3 g128 p16 | V L13 b2 g64 p48 | -0.00236 | -0.00140 | True |
| 23 | K L4 b2 g32 p32 | V L13 b2 g64 p48 | -0.00218 | -0.00101 | True |
| 23 | V L13 b2 g64 p48 | V L33 b4 g128 p16 | +0.00285 | +0.00193 | True |
| 23 | V L13 b2 g64 p48 | W L30 self_attn.q_proj w3 | +0.00255 | +0.00110 | True |

| trace | decode ranking (high dNLL first) | scorer ranking | identical |
|---|---|---|---|
| 18 | W L9 mlp.down_proj w2 > W L30 self_attn.q_proj w3 > V L13 b2 g64 p48 > K L4 b2 g32 p32 > K L22 b3 g128 p16 > V L33 b4 g128 p16 | W L9 mlp.down_proj w2 > W L30 self_attn.q_proj w3 > V L13 b2 g64 p48 > K L22 b3 g128 p16 > K L4 b2 g32 p32 > V L33 b4 g128 p16 | False |
| 19 | V L13 b2 g64 p48 > K L22 b3 g128 p16 > V L33 b4 g128 p16 > W L30 self_attn.q_proj w3 > W L9 mlp.down_proj w2 > K L4 b2 g32 p32 | V L13 b2 g64 p48 > W L30 self_attn.q_proj w3 > K L4 b2 g32 p32 > V L33 b4 g128 p16 > K L22 b3 g128 p16 > W L9 mlp.down_proj w2 | False |
| 21 | V L13 b2 g64 p48 > K L22 b3 g128 p16 > W L30 self_attn.q_proj w3 > W L9 mlp.down_proj w2 > K L4 b2 g32 p32 > V L33 b4 g128 p16 | V L13 b2 g64 p48 > K L22 b3 g128 p16 > W L9 mlp.down_proj w2 > W L30 self_attn.q_proj w3 > K L4 b2 g32 p32 > V L33 b4 g128 p16 | False |
| 23 | V L13 b2 g64 p48 > W L9 mlp.down_proj w2 > K L4 b2 g32 p32 > K L22 b3 g128 p16 > W L30 self_attn.q_proj w3 > V L33 b4 g128 p16 | W L9 mlp.down_proj w2 > V L13 b2 g64 p48 > K L4 b2 g32 p32 > W L30 self_attn.q_proj w3 > K L22 b3 g128 p16 > V L33 b4 g128 p16 | False |
| 29 | V L13 b2 g64 p48 > K L22 b3 g128 p16 > W L9 mlp.down_proj w2 > W L30 self_attn.q_proj w3 > V L33 b4 g128 p16 > K L4 b2 g32 p32 | V L13 b2 g64 p48 > W L30 self_attn.q_proj w3 > K L22 b3 g128 p16 > K L4 b2 g32 p32 > W L9 mlp.down_proj w2 > V L33 b4 g128 p16 | False |
| 30 | K L22 b3 g128 p16 > V L13 b2 g64 p48 > W L30 self_attn.q_proj w3 > K L4 b2 g32 p32 > V L33 b4 g128 p16 > W L9 mlp.down_proj w2 | W L30 self_attn.q_proj w3 > K L4 b2 g32 p32 > V L13 b2 g64 p48 > V L33 b4 g128 p16 > K L22 b3 g128 p16 > W L9 mlp.down_proj w2 | False |
| 38 | W L9 mlp.down_proj w2 > K L22 b3 g128 p16 > V L13 b2 g64 p48 > K L4 b2 g32 p32 > V L33 b4 g128 p16 > W L30 self_attn.q_proj w3 | W L9 mlp.down_proj w2 > V L13 b2 g64 p48 > K L4 b2 g32 p32 > V L33 b4 g128 p16 > W L30 self_attn.q_proj w3 > K L22 b3 g128 p16 | False |
| 44 | W L9 mlp.down_proj w2 > K L22 b3 g128 p16 > V L33 b4 g128 p16 > V L13 b2 g64 p48 > K L4 b2 g32 p32 > W L30 self_attn.q_proj w3 | W L9 mlp.down_proj w2 > K L22 b3 g128 p16 > W L30 self_attn.q_proj w3 > V L13 b2 g64 p48 > K L4 b2 g32 p32 > V L33 b4 g128 p16 | False |
