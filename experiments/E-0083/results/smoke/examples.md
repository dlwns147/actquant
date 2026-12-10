# Examples

## cwe_32k
- `cwe|s88030|0` gold ["dinner", "witness", "shipper", "kidney", "dew", "dive", "deduce", "amazon", "restructure", "shopper"]
  - KV16: score 1.00, first-token margin 1.12, mean lp -0.20, 44 tok: "1. shopper 2. witness 3. restructure 4. deduce 5. dive 6. kidney 7. amazon 8. shipper 9. dinner 10. dew"
  - KV4: score 1.00, first-token margin 1.12, mean lp -0.21, 44 tok: "1. shopper 2. witness 3. restructure 4. deduce 5. dive 6. kidney 7. amazon 8. shipper 9. dinner 10. dew"
  - KV2: score 1.00, first-token margin 1.25, mean lp -0.27, 44 tok: "1. restructure 2. shipper 3. amazon 4. shopper 5. deduce 6. witness 7. kidney 8. dive 9. dinner 10. dew"

## fwe_32k
- `fwe|s88040|0` gold ["yehhjh", "pcwxbx", "snmlby"]
  - KV16: score 1.00, first-token margin 0.00, mean lp -0.10, 21 tok: "\n\n1. yehhjh\n2. pcwxbx\n3. snmlby"
  - KV4: score 1.00, first-token margin 0.00, mean lp -0.10, 21 tok: "\n\n1. yehhjh\n2. pcwxbx\n3. snmlby"
  - KV2: score 1.00, first-token margin 0.62, mean lp -0.10, 21 tok: "\n\n1. yehhjh\n2. pcwxbx\n3. snmlby"

## icl_banking77_32k
- `icl_banking77|train|1b60ac99d019` gold ["7"]
  - KV16: score 1.00, first-token margin 7.00, mean lp -0.01, 3 tok: " 7"
  - KV4: score 1.00, first-token margin 7.25, mean lp -0.01, 3 tok: " 7"
  - KV2: score 1.00, first-token margin 9.69, mean lp -0.02, 3 tok: " 7"

## icl_clinic150_32k
- `icl_clinic150|test|2c368f3737b7` gold ["103"]
  - KV16: score 1.00, first-token margin 9.69, mean lp -0.00, 5 tok: " 103"
  - KV4: score 1.00, first-token margin 9.25, mean lp -0.00, 5 tok: " 103"
  - KV2: score 1.00, first-token margin 8.88, mean lp -0.01, 5 tok: " 103"

## json_kv_32k
- `json_kv|s88050|1` gold ["dd72fcbf-2be7-446e-bb06-af78f02e7fb2"]
  - KV16: score 1.00, first-token margin 5.38, mean lp -0.00, 31 tok: " dd72fcbf-2be7-446e-bb06-af78f02e7fb2"
  - KV4: score 1.00, first-token margin 5.12, mean lp -0.00, 31 tok: " dd72fcbf-2be7-446e-bb06-af78f02e7fb2"
  - KV2: score 1.00, first-token margin 4.62, mean lp -0.01, 31 tok: " dd72fcbf-2be7-446e-bb06-af78f02e7fb2"
  - KV4s: score 1.00, first-token margin 5.25, mean lp -0.00, 31 tok: " dd72fcbf-2be7-446e-bb06-af78f02e7fb2"
  - KV2s: score 0.00, first-token margin 3.75, mean lp -0.04, 30 tok: " dd72cbf-2be7-446e-bb06-af78f02e7fb2"
- `json_kv|s88050|0` gold ["e36a2112-5539-4c56-9e45-d510b44d258a"]
  - KV16: score 1.00, first-token margin 5.12, mean lp -0.00, 36 tok: " e36a2112-5539-4c56-9e45-d510b44d258a"
  - KV4: score 1.00, first-token margin 4.88, mean lp -0.00, 36 tok: " e36a2112-5539-4c56-9e45-d510b44d258a"
  - KV2: score 1.00, first-token margin 4.50, mean lp -0.00, 36 tok: " e36a2112-5539-4c56-9e45-d510b44d258a"
  - KV4s: score 1.00, first-token margin 4.50, mean lp -0.00, 36 tok: " e36a2112-5539-4c56-9e45-d510b44d258a"
  - KV2s: score 1.00, first-token margin 4.88, mean lp -0.00, 36 tok: " e36a2112-5539-4c56-9e45-d510b44d258a"

## kilt_hotpotqa_32k
- `kilt_hotpotqa|train|2ec682fe2f60` gold ["\"He's Just Not That Into You\""]
  - KV16: score 1.00, first-token margin 3.50, mean lp -0.05, 8 tok: " He's Just Not That Into You"
  - KV4: score 1.00, first-token margin 3.50, mean lp -0.06, 8 tok: " He's Just Not That Into You"
  - KV2: score 1.00, first-token margin 4.00, mean lp -0.02, 8 tok: " He's Just Not That Into You"

## kilt_nq_32k
- `kilt_nq|train|33228c338b06` gold ["30 April 1975"]
  - KV16: score 0.00, first-token margin 0.38, mean lp -0.20, 20 tok: " The US involvement in Vietnam ended with the fall of Saigon on 30 April 197"
  - KV4: score 0.00, first-token margin 0.12, mean lp -0.21, 20 tok: " The US involvement in Vietnam ended with the fall of Saigon on 30 April 197"
  - KV2: score 1.00, first-token margin 0.12, mean lp -0.16, 20 tok: " The Vietnam War ended with the fall of Saigon on 30 April 1975."
- `kilt_nq|train|30ff8439a10c` gold ["Chris Colfer"]
  - KV16: score 1.00, first-token margin 5.00, mean lp -0.00, 4 tok: " Chris Colfer"
  - KV4: score 1.00, first-token margin 5.25, mean lp -0.00, 4 tok: " Chris Colfer"
  - KV2: score 1.00, first-token margin 3.50, mean lp -0.02, 4 tok: " Chris Colfer"

## mk3_32k
- `mk3|s88000|0` gold ["cfa5d5fe-c9a0-449f-8c34-a3e7fb1ffe31"]
  - KV16: score 1.00, first-token margin 4.50, mean lp -0.02, 34 tok: ":\n\n**cfa5d5fe-c9a0-449f-8c34-a3e7fb1ffe31**"
  - KV4: score 1.00, first-token margin 4.38, mean lp -0.02, 34 tok: ":\n\n**cfa5d5fe-c9a0-449f-8c34-a3e7fb1ffe31**"
  - KV2: score 1.00, first-token margin 5.25, mean lp -0.02, 34 tok: ":\n\n**cfa5d5fe-c9a0-449f-8c34-a3e7fb1ffe31**"
  - KV4s: score 1.00, first-token margin 4.12, mean lp -0.01, 34 tok: ":\n\n**cfa5d5fe-c9a0-449f-8c34-a3e7fb1ffe31**"
  - KV2s: score 1.00, first-token margin 4.12, mean lp -0.02, 34 tok: ":\n\n**cfa5d5fe-c9a0-449f-8c34-a3e7fb1ffe31**"

## mrcr_32k
- `mrcr8|106` gold ["A23KXcb7u0I am not a thread, yet I weave impressions,  \nNot a sound, yet speak in silent expressions.  \nInvisible cloak that all perceive,  \nIn my presence
  - KV16: score 0.06, first-token margin 12.50, mean lp -0.01, 81 tok: "A23KXcb7u0I'm found in the way you dress and talk,  \nA unique expression, where some may balk.  \nI'm not a trend, yet ever in vogue,  \nI define you, like a personal code.  \nSome call me flair, ot
  - KV4: score 0.06, first-token margin 11.75, mean lp -0.01, 81 tok: "A23KXcb7u0I'm found in the way you dress and talk,  \nA unique expression, where some may balk.  \nI'm not a trend, yet ever in vogue,  \nI define you, like a personal code.  \nSome call me flair, ot
  - KV2: score 0.07, first-token margin 10.62, mean lp -0.01, 106 tok: "A23KXcb7u0I'm a silent statement, a voice without sound,  \nIn colors and patterns, where whispers abound.  \nA flair that's unique, yet often entwined,  \nWith trends of the moment or eras behind.  
  - KV4s: score 0.06, first-token margin 11.75, mean lp -0.01, 81 tok: "A23KXcb7u0I'm found in the way you dress and talk,  \nA unique expression, where some may balk.  \nI'm not a trend, yet ever in vogue,  \nI define you, like a personal code.  \nSome call me flair, ot
  - KV2s: score 0.06, first-token margin 8.25, mean lp -0.02, 81 tok: "A23KXcb7u0I'm found in the way you dress and talk,  \nA unique expression, where some may balk.  \nI'm not a trend, yet ever in vogue,  \nI define you, like a personal code.  \nSome call me flair, ot
- `mrcr8|133` gold ["niKoYaiOIS🌟 Exciting Times for Traders! 🌟\n\n🔍 Are you ready to dive into the dynamic world of trading? Whether you're a seasoned pro or just starting out, th
  - KV16: score 0.11, first-token margin 9.88, mean lp -0.00, 314 tok: "niKoYaiOIS🎉 Exciting News for All Aspiring Traders! 📈\n\nAre you ready to dive into the world of trading? Whether you're a seasoned pro or just starting out, the opportunities are endless! 🚀\n\n🔍 Why
  - KV4: score 0.11, first-token margin 9.88, mean lp -0.00, 314 tok: "niKoYaiOIS🎉 Exciting News for All Aspiring Traders! 📈\n\nAre you ready to dive into the world of trading? Whether you're a seasoned pro or just starting out, the opportunities are endless! 🚀\n\n🔍 Why
  - KV2: score 0.11, first-token margin 10.12, mean lp -0.01, 314 tok: "niKoYaiOIS🎉 Exciting News for All Aspiring Traders! 📈\n\nAre you ready to dive into the world of trading? Whether you're a seasoned pro or just starting out, the opportunities are endless! 🚀\n\n🔍 Why
  - KV4s: score 0.11, first-token margin 9.50, mean lp -0.00, 314 tok: "niKoYaiOIS🎉 Exciting News for All Aspiring Traders! 📈\n\nAre you ready to dive into the world of trading? Whether you're a seasoned pro or just starting out, the opportunities are endless! 🚀\n\n🔍 Why
  - KV2s: score 0.11, first-token margin 9.62, mean lp -0.01, 314 tok: "niKoYaiOIS🎉 Exciting News for All Aspiring Traders! 📈\n\nAre you ready to dive into the world of trading? Whether you're a seasoned pro or just starting out, the opportunities are endless! 🚀\n\n🔍 Why

## mv_32k
- `mv|s88010|0` gold ["1574986", "6348759", "8698732", "4828759"]
  - KV16: score 1.00, first-token margin 9.00, mean lp -0.02, 50 tok: ":\n\n*   **4828759**\n*   **8698732**\n*   **6348759**\n*   **1574986**"
  - KV4: score 1.00, first-token margin 8.88, mean lp -0.02, 50 tok: ":\n\n*   **4828759**\n*   **8698732**\n*   **6348759**\n*   **1574986**"
  - KV2: score 1.00, first-token margin 9.12, mean lp -0.03, 50 tok: ":\n\n*   **4828759**\n*   **8698732**\n*   **1574986**\n*   **6348759**"

## vt_32k
- `vt|s88020|0` gold ["GRQQI", "ICSLM", "RCOMU", "XQOTO", "GBNRM"]
  - KV16: score 1.00, first-token margin 6.75, mean lp -0.03, 16 tok: " GRQQI ICSLM RCOMU XQOTO GBNRM"
  - KV4: score 1.00, first-token margin 5.62, mean lp -0.03, 16 tok: " GRQQI ICSLM RCOMU XQOTO GBNRM"
  - KV2: score 1.00, first-token margin 3.75, mean lp -0.05, 16 tok: " GRQQI ICSLM RCOMU XQOTO GBNRM"

## json_kv_128k
- `json_kv|s88051|0` gold ["91924c67-a5af-4048-8fb7-8771d2c2855b"]
  - KV16: score 1.00, first-token margin 5.50, mean lp -0.00, 35 tok: " 91924c67-a5af-4048-8fb7-8771d2c2855b"
  - KV4: score 1.00, first-token margin 5.25, mean lp -0.00, 35 tok: " 91924c67-a5af-4048-8fb7-8771d2c2855b"
  - KV2: score 1.00, first-token margin 5.12, mean lp -0.00, 35 tok: " 91924c67-a5af-4048-8fb7-8771d2c2855b"

## vt_128k
- `vt|s88021|0` gold ["NNGZR", "ZGQTU", "UOIUV", "IKCXX", "DXXCV"]
  - KV16: score 1.00, first-token margin 7.38, mean lp -0.05, 17 tok: " NNGZR ZGQTU UOIUV IKCXX DXXCV"
  - KV4: score 1.00, first-token margin 7.38, mean lp -0.06, 60 tok: " NNGZR ZGQTU UOIUV IKCXX DXXCV\n\n**Breakdown of the chain:**\n1.  `VAR NNGZR = 71199` (Direct assignment)\n2.  `VAR ZGQTU = VAR NNGZR"
  - KV2: score 1.00, first-token margin 7.12, mean lp -0.02, 17 tok: " NNGZR ZGQTU UOIUV IKCXX DXXCV"
