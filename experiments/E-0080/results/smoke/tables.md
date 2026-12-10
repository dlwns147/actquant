## Measured peak (GiB) vs E-0068's formula

| batch | ctx | KV | state | formula | prefill peak | decode peak | overall | overall/formula | decode/formula | resident (W/KV/state) | unexplained | tok/s | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 8K | 2 | fp32 | 4.49 | 8.08 | 4.67 | 8.08 | 1.801 | 1.040 | 2.99 / 0.77 / 0.77 | 0.45% | 145.2 | 110 |
| 16 | 8K | 2 | s8ef | 4.68 | 8.08 | 4.94 | 8.08 | 1.725 | 1.055 | 2.99 / 0.77 / 0.97 | 0.42% | 115.5 | 138 |
| 16 | 8K | 2 | pace48 | 3.89 | 5.65 | 4.13 | 5.65 | 1.454 | 1.061 | 2.99 / 0.77 / 0.18 | 0.90% | 98.2 | 163 |
| 16 | 8K | 4 | fp32 | 4.99 | 8.57 | 5.17 | 8.57 | 1.719 | 1.036 | 2.99 / 1.27 / 0.77 | 0.37% | 115.3 | 139 |
| 16 | 8K | 4 | s8ef | 5.18 | 8.57 | 5.44 | 8.57 | 1.654 | 1.050 | 2.99 / 1.27 / 0.97 | 0.35% | 131.3 | 122 |
| 16 | 8K | 4 | pace48 | 4.39 | 6.21 | 4.63 | 6.21 | 1.415 | 1.055 | 2.99 / 1.28 / 0.18 | 0.76% | 95.9 | 167 |
| 16 | 8K | prog | fp32 | 4.49 | 8.08 | 4.67 | 8.08 | 1.801 | 1.040 | 2.99 / 0.77 / 0.77 | 0.45% | 137.0 | 117 |
| 16 | 8K | prog | s8ef | 4.68 | 8.08 | 4.94 | 8.08 | 1.725 | 1.055 | 2.99 / 0.77 / 0.97 | 0.42% | 132.0 | 121 |
| 16 | 8K | prog | pace48 | 3.89 | 5.65 | 4.13 | 6.06 | 1.559 | 1.061 | 2.99 / 0.77 / 0.18 | 0.90% | 95.9 | 167 |

## KV4 -> KV2 saving (GiB): projected = formula difference

| batch | ctx | state | projected | prefill | decode | overall | overall/projected | prog (overall) saving vs KV4 | prog / projected |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 8K | fp32 | 0.50 | 0.49 | 0.50 | 0.49 | 0.984 | 0.49 | 0.984 |
| 16 | 8K | s8ef | 0.50 | 0.49 | 0.50 | 0.49 | 0.984 | 0.49 | 0.984 |
| 16 | 8K | pace48 | 0.50 | 0.55 | 0.50 | 0.55 | 1.111 | 0.15 | 0.293 |

## Transients: shrink (prog, at N/2 tokens) and S8EF snapshot (GiB)

| KV | batch | ctx | phase | before | peak | after | transient over before | sec |
|---|---|---|---|---|---|---|---|---|
| 2 | 16 | 8K | snapshot | 4.53 | 4.82 | 4.73 | 0.29 | 0.00 |
| 4 | 16 | 8K | snapshot | 5.03 | 5.32 | 5.23 | 0.29 | 0.00 |
| prog | 16 | 8K | shrink | 4.56 | 5.62 | 4.25 | 1.06 | 0.10 |
| prog | 16 | 8K | snapshot | 4.53 | 4.82 | 4.73 | 0.29 | 0.00 |

## Live at the decode / prefill peak beyond the resident tensors (MiB)

- kv2 B16 8K fp32 prefill: peak 8.08 GiB (event replay 8.08), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kv2 B16 8K fp32 decode: peak 4.67 GiB (event replay 4.67), w4_unpack 126, gdn_rule 64
- kv2 B16 8K s8ef decode: peak 4.94 GiB (event replay 4.94), state_pack_unpack 210, gdn_rule 32
- kv2 B16 8K pace48 decode: peak 4.13 GiB (event replay 4.13), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kv2 B16 8K pace48 prefill: peak 5.65 GiB (event replay 5.65), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95
- kv4 B16 8K fp32 prefill: peak 8.57 GiB (event replay 8.57), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kv4 B16 8K fp32 decode: peak 5.17 GiB (event replay 5.17), w4_unpack 126, gdn_rule 64
- kv4 B16 8K s8ef decode: peak 5.44 GiB (event replay 5.44), state_pack_unpack 210, gdn_rule 32
- kv4 B16 8K pace48 decode: peak 4.63 GiB (event replay 4.63), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kv4 B16 8K pace48 prefill: peak 6.21 GiB (event replay 6.21), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 150
- kvprog B16 8K fp32 prefill_kv4_half: peak 7.95 GiB (event replay 7.95), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kvprog B16 8K pace48 prefill_kv4_half: peak 6.06 GiB (event replay 6.06), gdn_rule 962, model:forward 473, conv 257, state_pack_unpack 38
- kvprog B16 8K fp32 prefill: peak 8.08 GiB (event replay 8.08), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kvprog B16 8K fp32 decode: peak 4.67 GiB (event replay 4.67), w4_unpack 126, gdn_rule 64
- kvprog B16 8K s8ef decode: peak 4.94 GiB (event replay 4.94), state_pack_unpack 210, gdn_rule 32
- kvprog B16 8K pace48 decode: peak 4.13 GiB (event replay 4.13), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kvprog B16 8K pace48 prefill: peak 5.65 GiB (event replay 5.65), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95

## Decode with W4 unpacked once (BF16 weights, control; throughput only)


## Out of memory / incomplete


## Correctness (8 prompts)

{'prompt_len': 129, 'train_idx': [97, 583, 1230, 1462, 1588, 2239, 2272, 2340], 'w4_values_differing': 0}, steps 40

| arm | storage packed_deq vs f32: bit-identical steps / max diff | final cache values differing (K, V, state) | kernel vs dequantized: max / median diff, argmax agree | f32 vs sdpa attention: max, agree | packed vs E-0068 path: max / p99 / median diff, agree | flips | max sdpa margin at a flip | free-run first divergence |
|---|---|---|---|---|---|---|---|---|
| kvprog_fp32 | 1.0000 / 0 | 0, 0, 0 | 1.56 / 0.188, 1.0000 | 1.5, 1.0000 | 0.875 / 0.467 / 0.197, 1.0000 | 0 | 0 | [None, None, None, None, None, None, None, None] |
| kvprog_s8ef | 1.0000 / 0 | 0, 0, 0 | 1 / 0.234, 0.9969 | 2.19, 1.0000 | 1.84 / 1.05 / 0.25, 0.9969 | 1 | 0 | [None, None, None, None, None, None, 26, None] |
| kvprog_pace48 | 1.0000 / 0 | 0, 0, 0 | 4.59 / 0.5, 1.0000 | 3.84, 0.9906 | 5.88 / 2.79 / 0.531, 0.9906 | 3 | 0.125 | [None, None, 19, 19, None, None, None, 31] |
