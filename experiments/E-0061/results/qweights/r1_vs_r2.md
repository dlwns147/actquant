| bits | type | r1 (gates W-bit) | r2 (gates BF16) |
|---|---|---|---|
| W4 | attn k_proj | 0.004032 | 0.004037 |
| W4 | attn o_proj | 0.006937 | 0.00693 |
| W4 | attn q_proj | 0.0009564 | 0.0009562 |
| W4 | attn v_proj | 0.004185 | 0.004186 |
| W4 | gdn in_proj_a | 0.001488 | BF16 (0) |
| W4 | gdn in_proj_b | 0.00168 | BF16 (0) |
| W4 | gdn in_proj_qkv | 0.001688 | 0.001696 |
| W4 | gdn in_proj_z | 0.001113 | 0.00112 |
| W4 | gdn out_proj | 0.00715 | 0.007157 |
| W4 | mlp.down_proj | 0.005988 | 0.005988 |
| W4 | mlp.gate_proj | 0.002059 | 0.002057 |
| W4 | mlp.up_proj | 0.005031 | 0.005035 |
| W3 | attn k_proj | 0.01886 | 0.01876 |
| W3 | attn o_proj | 0.032 | 0.03197 |
| W3 | attn q_proj | 0.004788 | 0.004732 |
| W3 | attn v_proj | 0.01874 | 0.01865 |
| W3 | gdn in_proj_a | 0.007172 | BF16 (0) |
| W3 | gdn in_proj_b | 0.007787 | BF16 (0) |
| W3 | gdn in_proj_qkv | 0.008132 | 0.008185 |
| W3 | gdn in_proj_z | 0.005336 | 0.005389 |
| W3 | gdn out_proj | 0.03145 | 0.0314 |
| W3 | mlp.down_proj | 0.02735 | 0.02733 |
| W3 | mlp.gate_proj | 0.009845 | 0.009851 |
| W3 | mlp.up_proj | 0.02376 | 0.02373 |
| W2 | attn k_proj | 0.1093 | 0.1109 |
| W2 | attn o_proj | 0.1436 | 0.1428 |
| W2 | attn q_proj | 0.03705 | 0.03843 |
| W2 | attn v_proj | 0.1058 | 0.1064 |
| W2 | gdn in_proj_a | 0.05268 | BF16 (0) |
| W2 | gdn in_proj_b | 0.04029 | BF16 (0) |
| W2 | gdn in_proj_qkv | 0.05512 | 0.05547 |
| W2 | gdn in_proj_z | 0.03416 | 0.03416 |
| W2 | gdn out_proj | 0.1359 | 0.1356 |
| W2 | mlp.down_proj | 0.1281 | 0.127 |
| W2 | mlp.gate_proj | 0.06818 | 0.06742 |
| W2 | mlp.up_proj | 0.1428 | 0.1424 |

| bits | block rel. MSE | r1 | r2 |
|---|---|---|---|
| W4 | median | 0.003054 | 0.003037 |
| W4 | mean | 0.003763 | 0.003756 |
| W4 | max | 0.01202 | 0.012 |
| W4 | layer 0 | 0.01202 | 0.012 |
| W4 | last layer | 0.00237 | 0.002378 |
| W3 | median | 0.01489 | 0.01484 |
| W3 | mean | 0.01783 | 0.01777 |
| W3 | max | 0.05505 | 0.05496 |
| W3 | layer 0 | 0.05505 | 0.05496 |
| W3 | last layer | 0.01053 | 0.01057 |
| W2 | median | 0.1012 | 0.1019 |
| W2 | mean | 0.112 | 0.1124 |
| W2 | max | 0.343 | 0.3429 |
| W2 | layer 0 | 0.343 | 0.3429 |
| W2 | last layer | 0.04801 | 0.0474 |

W4: n quantized linears r1 186 / r2 150; time r1 443.8 s / r2 320.3 s
W3: n quantized linears r1 186 / r2 150; time r1 175.3 s / r2 159.3 s
W2: n quantized linears r1 186 / r2 150; time r1 443.8 s / r2 319.8 s
