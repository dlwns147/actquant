(3) accuracy per arm and task (n, acc, wrong_record, malformed, margin median, mean generated tokens, s/item)

| task | arm | n | acc | wrong_rec | malformed | margin med | n_gen | s/item |
|---|---|---|---|---|---|---|---|---|
| lookup8k | bf16 | 2 | 1.00 | 0.00 | 0.00 | 10.81 | 4.0 | 1.88 |
| lookup8k | ref | 2 | 1.00 | 0.00 | 0.00 | 10.97 | 4.0 | 1.58 |
| lookup8k | base3 | 2 | 0.50 | 0.00 | 0.50 | 0.06 | 5.0 | 1.60 |
| lookup8k | base2 | 2 | 0.00 | 0.00 | 1.00 | -6.89 | 34.5 | 2.29 |
| lookup8k | spike | 2 | 0.50 | 0.50 | 0.00 | 0.66 | 4.0 | 2.09 |
| lookup8k | fisher | 2 | 1.00 | 0.00 | 0.00 | 2.97 | 5.0 | 1.86 |
| lookup8k | rand | 2 | 0.50 | 0.00 | 0.50 | 0.13 | 27.5 | 2.44 |
| mkniah16k | bf16 | 2 | 1.00 | 0.00 | 0.00 | 9.75 | 9.0 | 2.38 |
| mkniah16k | ref | 2 | 1.00 | 0.00 | 0.00 | 9.88 | 9.0 | 2.08 |
| mkniah16k | base3 | 2 | 1.00 | 0.00 | 0.00 | 1.56 | 9.0 | 2.08 |
| mkniah16k | base2 | 2 | 0.00 | 0.00 | 1.00 | -1.00 | 15.0 | 2.21 |
| mkniah16k | spike | 2 | 1.00 | 0.00 | 0.00 | 2.25 | 9.0 | 3.05 |
| mkniah16k | fisher | 2 | 1.00 | 0.00 | 0.00 | 2.50 | 9.0 | 2.74 |
| mkniah16k | rand | 2 | 1.00 | 0.00 | 0.00 | 2.44 | 9.0 | 2.74 |

(3b) accuracy by needle depth decile (correct / n)

| task | arm | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lookup8k | bf16 | 2/2 | - | - | - | - | - | - | - | - | - |
| lookup8k | ref | 2/2 | - | - | - | - | - | - | - | - | - |
| lookup8k | base3 | 1/2 | - | - | - | - | - | - | - | - | - |
| lookup8k | base2 | 0/2 | - | - | - | - | - | - | - | - | - |
| lookup8k | spike | 1/2 | - | - | - | - | - | - | - | - | - |
| lookup8k | fisher | 2/2 | - | - | - | - | - | - | - | - | - |
| lookup8k | rand | 1/2 | - | - | - | - | - | - | - | - | - |
| mkniah16k | bf16 | 1/1 | 1/1 | - | - | - | - | - | - | - | - |
| mkniah16k | ref | 1/1 | 1/1 | - | - | - | - | - | - | - | - |
| mkniah16k | base3 | 1/1 | 1/1 | - | - | - | - | - | - | - | - |
| mkniah16k | base2 | 0/1 | 0/1 | - | - | - | - | - | - | - | - |
| mkniah16k | spike | 1/1 | 1/1 | - | - | - | - | - | - | - | - |
| mkniah16k | fisher | 1/1 | 1/1 | - | - | - | - | - | - | - | - |
| mkniah16k | rand | 1/1 | 1/1 | - | - | - | - | - | - | - | - |

resident decoder-linear weight bytes: bf16 2618.2 MiB, ref 1350.0 MiB, base 531.8 MiB, spike 556.8 MiB, fisher 556.8 MiB, rand 556.8 MiB

(4) base-to-ref gap and paired discordant counts

- lookup8k|base3: {"gap_pp": 50.0, "ref_only": 1, "base_only": 0, "n": 2}
- lookup8k|base2: {"gap_pp": 100.0, "ref_only": 2, "base_only": 0, "n": 2}
- lookup8k|bf16_vs_ref: {"diff_pp": 0.0, "bf16_only": 0, "ref_only": 0, "n": 2}
- mkniah16k|base3: {"gap_pp": 0.0, "ref_only": 0, "base_only": 0, "n": 2}
- mkniah16k|base2: {"gap_pp": 100.0, "ref_only": 2, "base_only": 0, "n": 2}
- mkniah16k|bf16_vs_ref: {"diff_pp": 0.0, "bf16_only": 0, "ref_only": 0, "n": 2}

(5) restore arms: discordant pairs, recovery, row overlap

- lookup8k|spike_vs_fisher: {"x_only": 0, "y_only": 1, "discordant": 1, "n": 2}
- lookup8k|spike_vs_rand: {"x_only": 0, "y_only": 0, "discordant": 0, "n": 2}
- lookup8k|fisher_vs_rand: {"x_only": 1, "y_only": 0, "discordant": 1, "n": 2}
- lookup8k|recovery_spike: 0.0
- lookup8k|recovery_fisher: 1.0
- lookup8k|recovery_rand: 0.0
- mkniah16k|spike_vs_fisher: {"x_only": 0, "y_only": 0, "discordant": 0, "n": 2}
- mkniah16k|spike_vs_rand: {"x_only": 0, "y_only": 0, "discordant": 0, "n": 2}
- mkniah16k|fisher_vs_rand: {"x_only": 0, "y_only": 0, "discordant": 0, "n": 2}
- mkniah16k|recovery_spike: null
- mkniah16k|recovery_fisher: null
- mkniah16k|recovery_rand: null
- jaccard_fisher_vs_spike_rows: 0.023729893295110688
- n_overlap_rows: 596
- fisher_mass_share_spike_tensors: 0.041351958085275274
- fisher_rows_by_kind: {"linear_attn.in_proj_qkv": 707, "linear_attn.out_proj": 2529, "mlp.up_proj": 2515, "mlp.down_proj": 3528, "self_attn.o_proj": 969, "mlp.gate_proj": 1295, "self_attn.k_proj": 117, "self_attn.v_proj": 929, "linear_attn.in_proj_z": 510, "self_attn.q_proj": 283, "linear_attn.in_proj_a": 11, "linear_attn.in_proj_b": 31}

(6) cost and projection

- sec_per_item: {"lookup8k|bf16": 1.875, "lookup8k|ref": 1.58, "lookup8k|base3": 1.605, "lookup8k|base2": 2.295, "lookup8k|spike": 2.0949999999999998, "lookup8k|fisher": 1.865, "lookup8k|rand": 2.435, "mkniah16k|bf16": 2.375, "mkniah16k|ref": 2.08, "mkniah16k|base3": 2.08, "mkniah16k|base2": 2.215, "mkniah16k|spike": 3.05, "mkniah16k|fisher": 2.74, "mkniah16k|rand": 2.74}
- fisher: {"n_prompts": 2, "sec_total": 21.727553129196167, "sec_per_prompt": 7.94, "peak_gb": 10.454192161560059, "weights": "BF16"}
- projection: {"lookup8k": {"discordant_rate": 0.5, "gap": 0.5, "n_for_40_discordant": 80, "n_for_se_0_05": 800, "n_projected": 800, "sec_per_item_all5_arms": 9.58, "gpu_h": 2.128888888888889}, "mkniah16k": {"discordant_rate": 0.0, "gap": 0.0, "n_for_40_discordant": null, "n_for_se_0_05": null, "n_projected": null, "sec_per_item_all5_arms": 12.690000000000001, "gpu_h": null}}
