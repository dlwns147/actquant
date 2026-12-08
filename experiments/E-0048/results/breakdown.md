
By model x arm x task x L (vs fake)

| model | arm | task | L | n | top-1 agree | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|---|---|
| llama | fake32 | json_kv | 16384 | 128 | 0.9935 | 0.0072 | 0.750 |
| llama | fake32 | json_kv | 2048 | 128 | 0.9960 | 0.0054 | 0.789 |
| llama | fake32 | wikitext2 | 16384 | 128 | 0.9895 | 0.0146 | 0.492 |
| llama | fake32 | wikitext2 | 2048 | 128 | 0.9891 | 0.0134 | 0.484 |
| llama | new | json_kv | 16384 | 128 | 0.9941 | 0.0073 | 0.727 |
| llama | new | json_kv | 2048 | 128 | 0.9966 | 0.0050 | 0.812 |
| llama | new | wikitext2 | 16384 | 128 | 0.9886 | 0.0150 | 0.477 |
| llama | new | wikitext2 | 2048 | 128 | 0.9886 | 0.0138 | 0.492 |
| llama | old | json_kv | 16384 | 32 | 0.9668 | 0.0657 | 0.406 |
| llama | old | json_kv | 2048 | 32 | 0.9771 | 0.0277 | 0.375 |
| llama | old | wikitext2 | 16384 | 32 | 0.9668 | 0.0411 | 0.125 |
| llama | old | wikitext2 | 2048 | 32 | 0.9712 | 0.0345 | 0.156 |
| qwen25 | fake32 | json_kv | 16384 | 128 | 0.9938 | 0.0104 | 0.750 |
| qwen25 | fake32 | json_kv | 2048 | 128 | 0.9924 | 0.0116 | 0.641 |
| qwen25 | fake32 | wikitext2 | 16384 | 128 | 0.9860 | 0.0174 | 0.414 |
| qwen25 | fake32 | wikitext2 | 2048 | 128 | 0.9871 | 0.0164 | 0.383 |
| qwen25 | new | json_kv | 16384 | 128 | 0.9932 | 0.0107 | 0.742 |
| qwen25 | new | json_kv | 2048 | 128 | 0.9918 | 0.0118 | 0.633 |
| qwen25 | new | wikitext2 | 16384 | 128 | 0.9867 | 0.0176 | 0.500 |
| qwen25 | new | wikitext2 | 2048 | 128 | 0.9857 | 0.0165 | 0.375 |
| qwen25 | old | json_kv | 16384 | 32 | 0.9292 | 0.1896 | 0.406 |
| qwen25 | old | json_kv | 2048 | 32 | 0.9424 | 0.1607 | 0.281 |
| qwen25 | old | wikitext2 | 16384 | 32 | 0.9692 | 0.0424 | 0.250 |
| qwen25 | old | wikitext2 | 2048 | 32 | 0.9600 | 0.0441 | 0.094 |
| qwen3 | fake32 | json_kv | 16384 | 128 | 0.9911 | 0.0083 | 0.641 |
| qwen3 | fake32 | json_kv | 2048 | 128 | 0.9939 | 0.0059 | 0.688 |
| qwen3 | fake32 | wikitext2 | 16384 | 128 | 0.9885 | 0.0161 | 0.477 |
| qwen3 | fake32 | wikitext2 | 2048 | 128 | 0.9877 | 0.0160 | 0.445 |
| qwen3 | new | json_kv | 16384 | 128 | 0.9926 | 0.0076 | 0.695 |
| qwen3 | new | json_kv | 2048 | 128 | 0.9940 | 0.0060 | 0.680 |
| qwen3 | new | wikitext2 | 16384 | 128 | 0.9886 | 0.0166 | 0.484 |
| qwen3 | new | wikitext2 | 2048 | 128 | 0.9875 | 0.0159 | 0.477 |
| qwen3 | old | json_kv | 16384 | 32 | 0.9546 | 0.1029 | 0.438 |
| qwen3 | old | json_kv | 2048 | 32 | 0.9722 | 0.0266 | 0.250 |
| qwen3 | old | wikitext2 | 16384 | 32 | 0.9668 | 0.0412 | 0.125 |
| qwen3 | old | wikitext2 | 2048 | 32 | 0.9653 | 0.0404 | 0.188 |

By model x arm x bits (vs fake)

| model | arm | bits | n | top-1 agree | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|---|
| llama | fake32 | b2 | 256 | 0.9911 | 0.0110 | 0.613 |
| llama | fake32 | b4 | 256 | 0.9929 | 0.0093 | 0.645 |
| llama | new | b2 | 256 | 0.9915 | 0.0112 | 0.609 |
| llama | new | b4 | 256 | 0.9926 | 0.0093 | 0.645 |
| llama | old | b2 | 64 | 0.9565 | 0.0672 | 0.141 |
| llama | old | b4 | 64 | 0.9844 | 0.0173 | 0.391 |
| qwen25 | fake32 | b2 | 256 | 0.9879 | 0.0166 | 0.465 |
| qwen25 | fake32 | b4 | 256 | 0.9917 | 0.0113 | 0.629 |
| qwen25 | new | b2 | 256 | 0.9871 | 0.0171 | 0.496 |
| qwen25 | new | b4 | 256 | 0.9916 | 0.0111 | 0.629 |
| qwen25 | old | b2 | 64 | 0.9143 | 0.1963 | 0.078 |
| qwen25 | old | b4 | 64 | 0.9861 | 0.0221 | 0.438 |
| qwen3 | fake32 | b2 | 256 | 0.9885 | 0.0132 | 0.527 |
| qwen3 | fake32 | b4 | 256 | 0.9921 | 0.0099 | 0.598 |
| qwen3 | new | b2 | 256 | 0.9888 | 0.0133 | 0.535 |
| qwen3 | new | b4 | 256 | 0.9926 | 0.0098 | 0.633 |
| qwen3 | old | b2 | 64 | 0.9438 | 0.0893 | 0.078 |
| qwen3 | old | b4 | 64 | 0.9856 | 0.0162 | 0.422 |

By model x arm x group (vs fake)

| model | arm | group | n | top-1 agree | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|---|
| llama | fake32 | g128 | 256 | 0.9917 | 0.0108 | 0.648 |
| llama | fake32 | g32 | 256 | 0.9924 | 0.0094 | 0.609 |
| llama | new | g128 | 256 | 0.9915 | 0.0109 | 0.617 |
| llama | new | g32 | 256 | 0.9925 | 0.0097 | 0.637 |
| llama | old | g128 | 64 | 0.9619 | 0.0582 | 0.234 |
| llama | old | g32 | 64 | 0.9790 | 0.0263 | 0.297 |
| qwen25 | fake32 | g128 | 256 | 0.9879 | 0.0155 | 0.473 |
| qwen25 | fake32 | g32 | 256 | 0.9918 | 0.0124 | 0.621 |
| qwen25 | new | g128 | 256 | 0.9880 | 0.0158 | 0.531 |
| qwen25 | new | g32 | 256 | 0.9907 | 0.0125 | 0.594 |
| qwen25 | old | g128 | 64 | 0.9314 | 0.1663 | 0.234 |
| qwen25 | old | g32 | 64 | 0.9690 | 0.0521 | 0.281 |
| qwen3 | fake32 | g128 | 256 | 0.9891 | 0.0124 | 0.535 |
| qwen3 | fake32 | g32 | 256 | 0.9915 | 0.0107 | 0.590 |
| qwen3 | new | g128 | 256 | 0.9891 | 0.0125 | 0.539 |
| qwen3 | new | g32 | 256 | 0.9923 | 0.0106 | 0.629 |
| qwen3 | old | g128 | 64 | 0.9558 | 0.0777 | 0.234 |
| qwen3 | old | g32 | 64 | 0.9736 | 0.0279 | 0.266 |

By model x arm x sink (vs fake)

| model | arm | sink | n | top-1 agree | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|---|
| llama | fake32 | s0 | 256 | 0.9918 | 0.0101 | 0.617 |
| llama | fake32 | s8 | 256 | 0.9922 | 0.0101 | 0.641 |
| llama | new | s0 | 256 | 0.9919 | 0.0104 | 0.629 |
| llama | new | s8 | 256 | 0.9921 | 0.0101 | 0.625 |
| llama | old | s0 | 128 | 0.9705 | 0.0422 | 0.266 |
| qwen25 | fake32 | s0 | 256 | 0.9902 | 0.0142 | 0.543 |
| qwen25 | fake32 | s8 | 256 | 0.9894 | 0.0137 | 0.551 |
| qwen25 | new | s0 | 256 | 0.9904 | 0.0144 | 0.594 |
| qwen25 | new | s8 | 256 | 0.9883 | 0.0138 | 0.531 |
| qwen25 | old | s0 | 128 | 0.9502 | 0.1092 | 0.258 |
| qwen3 | fake32 | s0 | 256 | 0.9899 | 0.0116 | 0.551 |
| qwen3 | fake32 | s8 | 256 | 0.9907 | 0.0115 | 0.574 |
| qwen3 | new | s0 | 256 | 0.9896 | 0.0116 | 0.551 |
| qwen3 | new | s8 | 256 | 0.9918 | 0.0114 | 0.617 |
| qwen3 | old | s0 | 128 | 0.9647 | 0.0528 | 0.250 |

By model x arm x think (vs fake)

| model | arm | think | n | top-1 agree | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|---|
| llama | fake32 | t0 | 256 | 0.9929 | 0.0099 | 0.645 |
| llama | fake32 | t1 | 256 | 0.9912 | 0.0104 | 0.613 |
| llama | new | t0 | 256 | 0.9922 | 0.0099 | 0.617 |
| llama | new | t1 | 256 | 0.9918 | 0.0106 | 0.637 |
| llama | old | t0 | 128 | 0.9705 | 0.0422 | 0.266 |
| qwen25 | fake32 | t0 | 256 | 0.9894 | 0.0141 | 0.527 |
| qwen25 | fake32 | t1 | 256 | 0.9902 | 0.0138 | 0.566 |
| qwen25 | new | t0 | 256 | 0.9892 | 0.0140 | 0.578 |
| qwen25 | new | t1 | 256 | 0.9895 | 0.0143 | 0.547 |
| qwen25 | old | t0 | 128 | 0.9502 | 0.1092 | 0.258 |
| qwen3 | fake32 | t0 | 256 | 0.9889 | 0.0117 | 0.504 |
| qwen3 | fake32 | t1 | 256 | 0.9917 | 0.0114 | 0.621 |
| qwen3 | new | t0 | 256 | 0.9897 | 0.0117 | 0.543 |
| qwen3 | new | t1 | 256 | 0.9917 | 0.0114 | 0.625 |
| qwen3 | old | t0 | 128 | 0.9647 | 0.0528 | 0.250 |

By model x arm x task x L (arm vs fake32)

| model | arm | task | L | n | top-1 agree | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|---|---|
| llama | new | json_kv | 16384 | 128 | 0.9941 | 0.0069 | 0.742 |
| llama | new | json_kv | 2048 | 128 | 0.9967 | 0.0049 | 0.820 |
| llama | new | wikitext2 | 16384 | 128 | 0.9901 | 0.0147 | 0.500 |
| llama | new | wikitext2 | 2048 | 128 | 0.9879 | 0.0134 | 0.461 |
| llama | old | json_kv | 16384 | 32 | 0.9678 | 0.0657 | 0.469 |
| llama | old | json_kv | 2048 | 32 | 0.9775 | 0.0274 | 0.344 |
| llama | old | wikitext2 | 16384 | 32 | 0.9663 | 0.0410 | 0.094 |
| llama | old | wikitext2 | 2048 | 32 | 0.9697 | 0.0349 | 0.188 |
| qwen25 | new | json_kv | 16384 | 128 | 0.9933 | 0.0103 | 0.719 |
| qwen25 | new | json_kv | 2048 | 128 | 0.9927 | 0.0117 | 0.633 |
| qwen25 | new | wikitext2 | 16384 | 128 | 0.9858 | 0.0175 | 0.422 |
| qwen25 | new | wikitext2 | 2048 | 128 | 0.9867 | 0.0166 | 0.367 |
| qwen25 | old | json_kv | 16384 | 32 | 0.9312 | 0.1891 | 0.406 |
| qwen25 | old | json_kv | 2048 | 32 | 0.9458 | 0.1602 | 0.344 |
| qwen25 | old | wikitext2 | 16384 | 32 | 0.9712 | 0.0425 | 0.188 |
| qwen25 | old | wikitext2 | 2048 | 32 | 0.9639 | 0.0441 | 0.281 |
| qwen3 | new | json_kv | 16384 | 128 | 0.9929 | 0.0074 | 0.672 |
| qwen3 | new | json_kv | 2048 | 128 | 0.9934 | 0.0060 | 0.664 |
| qwen3 | new | wikitext2 | 16384 | 128 | 0.9884 | 0.0169 | 0.508 |
| qwen3 | new | wikitext2 | 2048 | 128 | 0.9873 | 0.0159 | 0.492 |
| qwen3 | old | json_kv | 16384 | 32 | 0.9497 | 0.1022 | 0.312 |
| qwen3 | old | json_kv | 2048 | 32 | 0.9712 | 0.0268 | 0.219 |
| qwen3 | old | wikitext2 | 16384 | 32 | 0.9653 | 0.0415 | 0.094 |
| qwen3 | old | wikitext2 | 2048 | 32 | 0.9629 | 0.0413 | 0.188 |

fake greedy json_kv exact (per model x L, counted once per arm row): {('llama', 2048): '265/288', ('llama', 16384): '246/288', ('qwen25', 2048): '211/288', ('qwen25', 16384): '158/288', ('qwen3', 2048): '267/288', ('qwen3', 16384): '223/288'}

step-0 (prefill) max |Δlogit| vs fake: llama fake32: zero 512/512, max 0.000; llama new: zero 512/512, max 0.000; llama old: zero 0/128, max 0.500; qwen25 fake32: zero 512/512, max 0.000; qwen25 new: zero 512/512, max 0.000; qwen25 old: zero 0/128, max 1.062; qwen3 fake32: zero 512/512, max 0.000; qwen3 new: zero 512/512, max 0.000; qwen3 old: zero 0/128, max 0.375

mismatch steps by fake top1-top2 margin (all models): {"fake32": {"prompts_with_mismatch": 646, "prompts": 1536, "margin<=0.125": 851, "margin<=0.5": 53, "margin>0.5": 9}, "new": {"prompts_with_mismatch": 628, "prompts": 1536, "margin<=0.125": 852, "margin<=0.5": 54, "margin>0.5": 10}, "old": {"margin<=0.125": 473, "prompts_with_mismatch": 285, "prompts": 384, "margin<=0.5": 231, "margin>0.5": 235}}
