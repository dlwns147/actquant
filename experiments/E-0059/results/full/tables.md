(3) accuracy per arm and task (n, acc, wrong_record, malformed, margin median, mean generated tokens, s/item)

| task | arm | n | acc | wrong_rec | malformed | margin med | n_gen | s/item |
|---|---|---|---|---|---|---|---|---|
| lookup8k | bf16 | 100 | 0.99 | 0.01 | 0.00 | 9.25 | 4.0 | 1.75 |
| lookup8k | ref | 100 | 0.99 | 0.01 | 0.00 | 9.34 | 4.0 | 1.74 |
| lookup8k | base3 | 100 | 0.35 | 0.12 | 0.53 | -0.06 | 7.9 | 1.84 |
| lookup8k | spike | 100 | 0.45 | 0.22 | 0.33 | 0.47 | 4.3 | 1.59 |
| lookup8k | fisher | 100 | 0.72 | 0.07 | 0.21 | 3.22 | 5.5 | 1.61 |
| lookup8k | rand | 100 | 0.38 | 0.06 | 0.56 | 1.09 | 16.8 | 1.86 |
| mkniah16k | bf16 | 100 | 1.00 | 0.00 | 0.00 | 9.94 | 9.0 | 2.36 |
| mkniah16k | ref | 100 | 1.00 | 0.00 | 0.00 | 10.00 | 9.0 | 2.35 |
| mkniah16k | base3 | 100 | 0.79 | 0.20 | 0.01 | 1.19 | 9.0 | 2.35 |
| mkniah16k | spike | 100 | 0.77 | 0.21 | 0.02 | 1.50 | 9.0 | 2.32 |
| mkniah16k | fisher | 100 | 0.97 | 0.02 | 0.01 | 2.44 | 9.0 | 2.31 |
| mkniah16k | rand | 100 | 0.86 | 0.14 | 0.00 | 1.87 | 9.0 | 2.31 |

(3b) accuracy by needle depth decile (correct / n)

| task | arm | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lookup8k | bf16 | 15/15 | 4/4 | 10/10 | 7/7 | 10/11 | 5/5 | 13/13 | 10/10 | 12/12 | 13/13 |
| lookup8k | ref | 15/15 | 4/4 | 10/10 | 7/7 | 10/11 | 5/5 | 13/13 | 10/10 | 12/12 | 13/13 |
| lookup8k | base3 | 6/15 | 2/4 | 5/10 | 2/7 | 2/11 | 3/5 | 5/13 | 2/10 | 3/12 | 5/13 |
| lookup8k | spike | 7/15 | 2/4 | 5/10 | 4/7 | 3/11 | 2/5 | 6/13 | 4/10 | 4/12 | 8/13 |
| lookup8k | fisher | 12/15 | 4/4 | 7/10 | 6/7 | 8/11 | 2/5 | 10/13 | 7/10 | 7/12 | 9/13 |
| lookup8k | rand | 8/15 | 0/4 | 7/10 | 2/7 | 3/11 | 1/5 | 5/13 | 5/10 | 4/12 | 3/13 |
| mkniah16k | bf16 | 13/13 | 7/7 | 8/8 | 12/12 | 9/9 | 13/13 | 12/12 | 4/4 | 9/9 | 13/13 |
| mkniah16k | ref | 13/13 | 7/7 | 8/8 | 12/12 | 9/9 | 13/13 | 12/12 | 4/4 | 9/9 | 13/13 |
| mkniah16k | base3 | 10/13 | 6/7 | 4/8 | 11/12 | 7/9 | 9/13 | 9/12 | 4/4 | 7/9 | 12/13 |
| mkniah16k | spike | 10/13 | 6/7 | 3/8 | 11/12 | 6/9 | 7/13 | 10/12 | 4/4 | 8/9 | 12/13 |
| mkniah16k | fisher | 13/13 | 6/7 | 8/8 | 12/12 | 8/9 | 13/13 | 12/12 | 4/4 | 8/9 | 13/13 |
| mkniah16k | rand | 12/13 | 7/7 | 6/8 | 10/12 | 6/9 | 11/13 | 9/12 | 4/4 | 8/9 | 13/13 |

resident decoder-linear weight bytes: bf16 2618.2 MiB, ref 1350.0 MiB, base 531.8 MiB, spike 556.8 MiB, fisher 556.8 MiB, rand 556.8 MiB

(4) base-to-ref gap and paired discordant counts

- lookup8k|base3: {"gap_pp": 64.0, "ref_only": 64, "base_only": 0, "n": 100}
- lookup8k|bf16_vs_ref: {"diff_pp": 0.0, "bf16_only": 0, "ref_only": 0, "n": 100}
- mkniah16k|base3: {"gap_pp": 20.999999999999996, "ref_only": 21, "base_only": 0, "n": 100}
- mkniah16k|bf16_vs_ref: {"diff_pp": 0.0, "bf16_only": 0, "ref_only": 0, "n": 100}

(5) restore arms: discordant pairs, recovery, row overlap

- lookup8k|spike_vs_fisher: {"x_only": 5, "y_only": 32, "discordant": 37, "n": 100}
- lookup8k|spike_vs_rand: {"x_only": 18, "y_only": 11, "discordant": 29, "n": 100}
- lookup8k|fisher_vs_rand: {"x_only": 37, "y_only": 3, "discordant": 40, "n": 100}
- lookup8k|recovery_spike: 0.15625000000000006
- lookup8k|recovery_fisher: 0.578125
- lookup8k|recovery_rand: 0.04687500000000004
- mkniah16k|spike_vs_fisher: {"x_only": 2, "y_only": 22, "discordant": 24, "n": 100}
- mkniah16k|spike_vs_rand: {"x_only": 5, "y_only": 14, "discordant": 19, "n": 100}
- mkniah16k|fisher_vs_rand: {"x_only": 14, "y_only": 3, "discordant": 17, "n": 100}
- mkniah16k|recovery_spike: -0.09523809523809534
- mkniah16k|recovery_fisher: 0.857142857142857
- mkniah16k|recovery_rand: 0.33333333333333315
- jaccard_fisher_vs_spike_rows: 0.031386262573932566
- n_overlap_rows: 727
- fisher_mass_share_spike_tensors: 0.031168323281809705
- fisher_rows_by_kind: {"linear_attn.out_proj": 2771, "mlp.down_proj": 4440, "linear_attn.in_proj_z": 471, "mlp.up_proj": 1477, "self_attn.v_proj": 782, "mlp.gate_proj": 594, "self_attn.o_proj": 206, "linear_attn.in_proj_qkv": 609, "self_attn.q_proj": 139, "self_attn.k_proj": 68, "linear_attn.in_proj_b": 38, "linear_attn.in_proj_a": 7}

(6) cost and projection

- sec_per_item: {"lookup8k|bf16": 1.7514, "lookup8k|ref": 1.7353, "lookup8k|base3": 1.8361, "lookup8k|spike": 1.5866, "lookup8k|fisher": 1.6072, "lookup8k|rand": 1.8649, "mkniah16k|bf16": 2.3622, "mkniah16k|ref": 2.3453, "mkniah16k|base3": 2.3461, "mkniah16k|spike": 2.3247, "mkniah16k|fisher": 2.3103, "mkniah16k|rand": 2.3063}
- fisher: {"n_prompts": 32, "sec_total": 351.12716364860535, "sec_per_prompt": 10.700312499999999, "peak_gb": 10.509856700897217, "weights": "base3"}
- projection: {"lookup8k": {"discordant_rate": 0.37, "gap": 0.64, "n_for_40_discordant": 109, "n_for_se_0_05": 362, "n_projected": 362, "sec_per_item_all5_arms": 8.6301, "gpu_h": 0.8678045000000001}, "mkniah16k": {"discordant_rate": 0.24, "gap": 0.20999999999999996, "n_for_40_discordant": 167, "n_for_se_0_05": 2177, "n_projected": 2177, "sec_per_item_all5_arms": 11.6327, "gpu_h": 7.034552194444444}}
