# E-0096 p3: teacher-forced fp traces through the HF and engine KV4 paths (descriptive)

Traces (idx, prompt tokens, generated tokens): [(91, 141, 300), (309, 38, 300), (407, 74, 300), (427, 84, 300)]; fixed own positions for K / V: [100].

## A. NLL of the fp trace (nats / token)

| variant | trace | mean NLL | mean dNLL vs fp [95% block bootstrap] | top-1 = trace token | share dNLL > 1 | dNLL 0-2K | 2-4K | 4-8K | 8K+ |
|---|---|---|---|---|---|---|---|---|---|
| fp | 91 | 0.2040 | +0.0000 [+0.0000, +0.0000] | 0.923 | 0.0000 | +0.0000 | +nan | +nan | +nan |
| fp | 309 | 0.1826 | +0.0000 [+0.0000, +0.0000] | 0.933 | 0.0000 | +0.0000 | +nan | +nan | +nan |
| fp | 407 | 0.2514 | +0.0000 [+0.0000, +0.0000] | 0.877 | 0.0000 | +0.0000 | +nan | +nan | +nan |
| fp | 427 | 0.1141 | +0.0000 [+0.0000, +0.0000] | 0.957 | 0.0000 | +0.0000 | +nan | +nan | +nan |
| **fp** | all (token-weighted) | 0.1880 | **+0.0000** [+0.0000, +0.0000] | | 0.0000 | | | | |
| hf_pad_pace | 91 | 0.2132 | +0.0092 [+0.0092, +0.0092] | 0.910 | 0.0033 | +0.0092 | +nan | +nan | +nan |
| hf_pad_pace | 309 | 0.2062 | +0.0236 [+0.0236, +0.0236] | 0.927 | 0.0100 | +0.0236 | +nan | +nan | +nan |
| hf_pad_pace | 407 | 0.2735 | +0.0221 [+0.0221, +0.0221] | 0.863 | 0.0000 | +0.0221 | +nan | +nan | +nan |
| hf_pad_pace | 427 | 0.1295 | +0.0154 [+0.0154, +0.0154] | 0.937 | 0.0067 | +0.0154 | +nan | +nan | +nan |
| **hf_pad_pace** | all (token-weighted) | 0.2056 | **+0.0176** [+0.0118, +0.0234] | | 0.0050 | | | | |
| hf_pad_fp | 91 | 0.2169 | +0.0129 [+0.0129, +0.0129] | 0.917 | 0.0067 | +0.0129 | +nan | +nan | +nan |
| hf_pad_fp | 309 | 0.2045 | +0.0219 [+0.0219, +0.0219] | 0.933 | 0.0067 | +0.0219 | +nan | +nan | +nan |
| hf_pad_fp | 407 | 0.2708 | +0.0194 [+0.0194, +0.0194] | 0.860 | 0.0000 | +0.0194 | +nan | +nan | +nan |
| hf_pad_fp | 427 | 0.1204 | +0.0063 [+0.0063, +0.0063] | 0.950 | 0.0033 | +0.0063 | +nan | +nan | +nan |
| **hf_pad_fp** | all (token-weighted) | 0.2032 | **+0.0151** [+0.0026, +0.0215] | | 0.0042 | | | | |
| hf_one_pace | 91 | 0.2151 | +0.0111 [+0.0111, +0.0111] | 0.913 | 0.0033 | +0.0111 | +nan | +nan | +nan |
| hf_one_pace | 309 | 0.1973 | +0.0147 [+0.0147, +0.0147] | 0.927 | 0.0033 | +0.0147 | +nan | +nan | +nan |
| hf_one_pace | 407 | 0.2786 | +0.0272 [+0.0272, +0.0272] | 0.873 | 0.0000 | +0.0272 | +nan | +nan | +nan |
| hf_one_pace | 427 | 0.1275 | +0.0134 [+0.0134, +0.0134] | 0.950 | 0.0067 | +0.0134 | +nan | +nan | +nan |
| **hf_one_pace** | all (token-weighted) | 0.2046 | **+0.0166** [+0.0091, +0.0250] | | 0.0033 | | | | |
| hf_one_fp | 91 | 0.2162 | +0.0121 [+0.0121, +0.0121] | 0.917 | 0.0067 | +0.0121 | +nan | +nan | +nan |
| hf_one_fp | 309 | 0.2025 | +0.0198 [+0.0198, +0.0198] | 0.933 | 0.0100 | +0.0198 | +nan | +nan | +nan |
| hf_one_fp | 407 | 0.2696 | +0.0182 [+0.0182, +0.0182] | 0.860 | 0.0000 | +0.0182 | +nan | +nan | +nan |
| hf_one_fp | 427 | 0.1194 | +0.0053 [+0.0053, +0.0053] | 0.957 | 0.0033 | +0.0053 | +nan | +nan | +nan |
| **hf_one_fp** | all (token-weighted) | 0.2019 | **+0.0139** [+0.0037, +0.0193] | | 0.0050 | | | | |
| eng_pace | 91 | 0.2181 | +0.0141 [+0.0141, +0.0141] | 0.907 | 0.0033 | +0.0141 | +nan | +nan | +nan |
| eng_pace | 309 | 0.2010 | +0.0184 [+0.0184, +0.0184] | 0.930 | 0.0100 | +0.0184 | +nan | +nan | +nan |
| eng_pace | 407 | 0.2734 | +0.0220 [+0.0220, +0.0220] | 0.873 | 0.0000 | +0.0220 | +nan | +nan | +nan |
| eng_pace | 427 | 0.1282 | +0.0141 [+0.0141, +0.0141] | 0.940 | 0.0067 | +0.0141 | +nan | +nan | +nan |
| **eng_pace** | all (token-weighted) | 0.2052 | **+0.0171** [+0.0130, +0.0221] | | 0.0050 | | | | |
| eng_fp | 91 | 0.2162 | +0.0122 [+0.0122, +0.0122] | 0.917 | 0.0067 | +0.0122 | +nan | +nan | +nan |
| eng_fp | 309 | 0.2040 | +0.0213 [+0.0213, +0.0213] | 0.933 | 0.0100 | +0.0213 | +nan | +nan | +nan |
| eng_fp | 407 | 0.2693 | +0.0179 [+0.0179, +0.0179] | 0.863 | 0.0000 | +0.0179 | +nan | +nan | +nan |
| eng_fp | 427 | 0.1190 | +0.0049 [+0.0049, +0.0049] | 0.957 | 0.0033 | +0.0049 | +nan | +nan | +nan |
| **eng_fp** | all (token-weighted) | 0.2021 | **+0.0141** [+0.0036, +0.0186] | | 0.0050 | | | | |

Variants: fp = HF fp (BF16 W, BF16 KV, fp32 state), batch 1; hf_pad_pace = HF W4+KIVI4, PACE48 state, 4 left-padded [= p1 path]; hf_pad_fp = HF W4+KIVI4, fp32 state, 4 left-padded; hf_one_pace = HF W4+KIVI4, PACE48 state, batch 1; hf_one_fp = HF W4+KIVI4, fp32 state, batch 1; eng_pace = engine W4+KIVI4 no rot, PACE48 state; eng_fp = engine W4+KIVI4 no rot, fp32 state [= p2 kv4norot path]

## B. Held K / V at the fixed own positions: relative error vs the fp path (mean over positions and traces)

| variant | K L3 | K L7 | K L11 | K L15 | K L19 | K L23 | K L27 | K L31 | V L3 | V L7 | V L11 | V L15 | V L19 | V L23 | V L27 | V L31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hf_pad_pace | 0.224 | 0.226 | 0.273 | 0.285 | 0.242 | 0.206 | 0.207 | 0.184 | 0.302 | 0.279 | 0.341 | 0.371 | 0.313 | 0.271 | 0.240 | 0.129 |
| hf_pad_fp | 0.155 | 0.174 | 0.205 | 0.246 | 0.212 | 0.190 | 0.190 | 0.181 | 0.213 | 0.209 | 0.255 | 0.348 | 0.286 | 0.240 | 0.217 | 0.128 |
| hf_one_pace | 0.221 | 0.228 | 0.273 | 0.287 | 0.237 | 0.206 | 0.206 | 0.185 | 0.298 | 0.283 | 0.342 | 0.373 | 0.314 | 0.267 | 0.241 | 0.128 |
| hf_one_fp | 0.153 | 0.174 | 0.204 | 0.242 | 0.212 | 0.189 | 0.190 | 0.180 | 0.214 | 0.210 | 0.254 | 0.343 | 0.286 | 0.239 | 0.216 | 0.128 |
| eng_pace | 0.223 | 0.230 | 0.274 | 0.292 | 0.239 | 0.209 | 0.209 | 0.186 | 0.298 | 0.282 | 0.346 | 0.381 | 0.315 | 0.269 | 0.242 | 0.128 |
| eng_fp | 0.154 | 0.176 | 0.205 | 0.245 | 0.214 | 0.190 | 0.191 | 0.181 | 0.214 | 0.211 | 0.255 | 0.346 | 0.289 | 0.240 | 0.216 | 0.128 |

### B2. Relative error by position (mean over layers and traces)

| variant | K/V | pos 100 |
|---|---|---|
| hf_pad_pace | K | 0.231 |
| hf_pad_pace | V | 0.281 |
| hf_pad_fp | K | 0.194 |
| hf_pad_fp | V | 0.237 |
| hf_one_pace | K | 0.230 |
| hf_one_pace | V | 0.281 |
| hf_one_fp | K | 0.193 |
| hf_one_fp | V | 0.236 |
| eng_pace | K | 0.233 |
| eng_pace | V | 0.283 |
| eng_fp | K | 0.195 |
| eng_fp | V | 0.237 |

### B3. Difference between two variants' held K / V, relative to the fp K / V norm (mean over layers, positions, traces)

| a | b | K | V |
|---|---|---|---|
| hf_one_fp | eng_fp | 0.0319 | 0.0444 |
| hf_one_pace | eng_pace | 0.0550 | 0.0754 |
| hf_pad_pace | eng_fp | 0.1511 | 0.2013 |
| hf_pad_pace | hf_one_pace | 0.0860 | 0.1146 |
| hf_pad_pace | hf_pad_fp | 0.1520 | 0.2023 |

pad per trace in hf_pad_*: [0, 103, 67, 57]
W4 check (engine, packed vs fake): [{'n': 200, 'linears_differ': 0, 'values_differ': 0}, {'n': 200, 'linears_differ': 0, 'values_differ': 0}]; wall s / peak GiB: fp 64 / 8.0, hf_pad_pace 51 / 14.7, hf_pad_fp 27 / 14.7, hf_one_pace 78 / 14.7, hf_one_fp 67 / 14.7, eng_pace 60 / 14.7, eng_fp 50 / 14.7
