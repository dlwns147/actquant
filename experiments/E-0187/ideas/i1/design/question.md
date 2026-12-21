# E-0187

Question: Solution from the E-0185 mechanism without future-read prediction: does deferred commit (re-encode the GDN state every p writes, intermediate writes replayed from a short bf16 k,v,a,b buffer at read) reduce per-byte damage more than spending the same bytes on width, on ALL GDN heads at equal measured bytes vs HX1017+quad?
Goal sentence: Build our own theory-grounded per-head state width cost model that beats published state methods at equal measured memory

## Scored results
(none yet)
