# Newest measurements (2027-01-02 15:10), no reading of ours
User, 15:08: "그래서 왜 아직도 내가 설정한 기여에서  근본적인 진행이 없는 거지?"
1. KOR logic .50, 208 items x 2 draws, 60 slots, one limit (checked on 110 memory-cut texts), same prefixes up to the first cut (416 of 416):
| | KV cut as the method | KV never cut |
|---|---|---|
| state falls as the method | 52.6 right, 86.1 ended | NOT MEASURED |
| state at 8 bit | 52.2 right, 87.5 ended | 54.3 right, 90.1 ended |
KV with the state at 8 bit: right +2.16 [-0.96, 5.53], ended +2.64 [-0.48, 5.77], right among both ended +0.57 [-2.06, 3.40].
2. Counters .50 (step 399 c), lines of 100: KV never cut, state falls: +2.01 [0.57, 3.41] over the method; neither cut +1.02 [-0.23, 2.25]; state at 8 bit, KV cut: -0.25 [-1.31, 0.79].
3. 8K maths + puzzles .50: state at 8 bit -2.50 [-5.50, 0.50]; KV never cut and state at 8 bit -1.25 [-5.00, 2.50]; KV alone with the state at 8 bit +1.25 [-2.38, 4.88] (60 against 100 slots).
4. Falcon-H1R-7B counters: nothing lowered, exact state - coded +3.13 [1.00, 5.66]; exact KV +2.00 [0.42, 3.94]; stochastic rounding +1.60 [0.18, 2.93]; all cuts of the method together +0.7 [-0.5, 1.9]; puzzles: method 78.9 / 78.4, uncompressed 74.5 on other samples. No Falcon cell with the state or KV restored on puzzles or KOR.
5. Review 0102-1500: one reviewer asks for the missing cell of table 1 (1 to 2 GPU-h), the other for the same ceilings on Falcon-H1R-7B, files first (12 to 20 GPU-h). Specs, launcher and frozen reader of the missing cell are ready.
6. GPU hours left: about 84.
