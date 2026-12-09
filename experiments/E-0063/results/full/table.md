| arm | n | acc (capped wrong) | acc stored | cap hits | median tokens | measured bits/value | basis | tok/s | wall s | GPU-h for 300 items |
|---|---|---|---|---|---|---|---|---|---|---|
| rtn8 | 40 | 0.100 | 0.325 | 0.875 | 4096 | 8.3750 | packed tensors nbytes | 624.2 | 245 | 0.51 |
| weyl8 | 40 | 0.450 | 0.600 | 0.525 | 4096 | 8.3750 | packed tensors nbytes | 462.2 | 269 | 0.56 |
| ef8 | 40 | 0.475 | 0.500 | 0.475 | 3089 | 24.3750 | packed tensors nbytes | 396.6 | 281 | 0.58 |
| ef62 | 40 | 0.100 | 0.275 | 0.850 | 4096 | 8.3750 | packed tensors nbytes | 474.4 | 320 | 0.67 |
| pace48 | 40 | 0.475 | 0.500 | 0.450 | 3453 | 6.4375 | statequant.report formula over the calib | 559.2 | 213 | 0.44 |
| weyl644 | 40 | 0.075 | 0.225 | 0.825 | 4096 | 6.4375 | packed tensors nbytes | 562.3 | 268 | 0.56 |
