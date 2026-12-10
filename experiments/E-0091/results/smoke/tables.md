## Per model x cell x arm x split

| model | cell | arm | split | n | score | finish | tok mean | tok med | cell-specific | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | A | fp16 | smoke | 2 | 0.095 | 0.000 | 768 | 768 | P 0.083 R 0.111 R1st 0.100 R2nd 0.125 | {'capped': 2} |
| dense | A | w4kv4 | smoke | 2 | 0.045 | 0.000 | 768 | 768 | P 0.038 R 0.056 R1st 0.100 R2nd 0.000 | {'capped': 2} |
| dense | A | w4kv2 | smoke | 2 | 0.000 | 0.000 | 768 | 768 | P 0.000 R 0.000 R1st 0.000 R2nd 0.000 | {'capped_loop': 2} |
| dense | B | fp16 | smoke | 2 | 1.000 | 1.000 | 486 | 486 | partial 1.000 len/gold med 1.01 {'correct_trace': 2, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 0} gold>cap 0 | {'correct_trace': 2} |
| dense | B | w4kv4 | smoke | 2 | 0.500 | 0.500 | 598 | 598 | partial 0.500 len/gold med 1.21 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 1} gold>cap 0 | {'correct_trace': 1, 'capped_loop': 1} |
| dense | B | w4kv2 | smoke | 2 | 0.500 | 0.500 | 598 | 598 | partial 0.500 len/gold med 1.21 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 1} gold>cap 0 | {'correct_trace': 1, 'capped': 1} |

## Paired FP - arm (main split only; 95% bootstrap: cell A by website, cell B by item)

| model | cell | arm | n | clusters | FP score | arm score | gap | 95% | FP finish | arm finish | finish gap | 95% | median tokens arm/FP (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Largest-loss examples (2 per model x cell x arm, main split: FP score - arm score, then longer output)

- **dense A w4kv4** `As|W111_2k_1_filtered` FP 0.190 (capped, 768 tok, first margin 3.0) vs arm 0.091 (capped, 768 tok, first margin 0.5, mean margin 19.32, tokens with margin<1: 4)
  - FP tail: `'Greenwich, CT\tVal Blavatnik, Olga Blavatnik, Andrea M Devlin, Larisa Blavatnik\nJack Halvery Mars\tCanton, MI\t80+\tLivonia, MI, Detroit, MI\tMelissa Amy Israel, Michele Renee Lundberg, Madeline Joyce Mars'`
  - arm tail: `' Scott, Donald Wade Scott II, Donna Jean Scott, Mitchell Gregory Scott\nCharles Frederick Koch\tLake Orion, MI\t80+\tMission, TX, Palmview, TX, Pontiac, MI\tCharles Fredirich Koch, Martha Marie Koch, Peggy'`
- **dense A w4kv4** `As|W111_2k_1` FP 0.000 (capped, 768 tok, first margin 2.75) vs arm 0.000 (capped, 768 tok, first margin 2.5, mean margin 19.79, tokens with margin<1: 5)
  - FP tail: `'+\t\t80+\tBaltimore, MD, Detroit, MI, Augusta, WV\t\t, Juanita P Thompson, James Alexander Walton\nBob Lee Walton\tRochester Hills, MI\t60s\t\t60s\tBob Wagton, Robert Walton Junior, Bob Lee Walton Junior, Robert'`
  - arm tail: `'\tN/A\nJames Zhiyan Huang\tTroy, MI\t50s\t\tN/A\t\tN/A\nRachel Dallas-Cecelia Dalio\tOrtonville, MI\t20s\t\tN/A\t\tN/A\nThomas P Peterffy\tPalm Beach, FL\t70s\t\tN/A\t\tN/A\nRamona Kay Pera\tLawrence, MI\t70s\t\tN/A\t\tN/A\nErnest'`
- **dense A w4kv2** `As|W111_2k_1_filtered` FP 0.190 (capped, 768 tok, first margin 3.0) vs arm 0.000 (capped_loop, 768 tok, first margin 0.5, mean margin 12.68, tokens with margin<1: 21)
  - FP tail: `'Greenwich, CT\tVal Blavatnik, Olga Blavatnik, Andrea M Devlin, Larisa Blavatnik\nJack Halvery Mars\tCanton, MI\t80+\tLivonia, MI, Detroit, MI\tMelissa Amy Israel, Michele Renee Lundberg, Madeline Joyce Mars'`
  - arm tail: `'s Alexander Walton\nJames Alexander Walton\tFerndale, MI\t\t,\xa0Baltimore, MD,\xa0Detroit, MI,\xa0Augusta, WV\t\t,\xa0Mary F Driscoll,\xa0Juanita Payne,\xa0Regina Marchelle Payne,\xa0Juanita P Thompson,\xa0James Alexander Walton\n'`
- **dense A w4kv2** `As|W111_2k_1` FP 0.000 (capped, 768 tok, first margin 2.75) vs arm 0.000 (capped_loop, 768 tok, first margin 2.5, mean margin 9.80, tokens with margin<1: 47)
  - FP tail: `'+\t\t80+\tBaltimore, MD, Detroit, MI, Augusta, WV\t\t, Juanita P Thompson, James Alexander Walton\nBob Lee Walton\tRochester Hills, MI\t60s\t\t60s\tBob Wagton, Robert Walton Junior, Bob Lee Walton Junior, Robert'`
  - arm tail: `'mes Alexander Walton\tOrange City, FL\t60s\t\tJames Alexander Walton\t\tOrange City, FL, etc.\t\tJames Alexander Walton\nJames Alexander Walton\tOrange City, FL\t60s\t\tJames Alexander Walton\t\tOrange City, FL, etc'`
- **dense B w4kv4** `Bs05|27` FP 1.000 (correct_trace, 537 tok, first margin 4.5) vs arm 0.000 (capped_loop, 768 tok, first margin 6.62, mean margin 18.26, tokens with margin<1: 5)
  - FP tail: `"ow we have found the target, let's trace back the solution:\nFinal step: 1 + 39 = 40\nThe step before: 17 - 16 = 1\nThe first step: 15 + 1 = 16\n\n<Solution>\n15 + 1 = 16\n17 - 16 = 1\n1 + 39 = 40\n</Solution>"`
  - arm tail: `'s branch.\n    |- Try 32 / 1 = 32. Add 32 to the number set. Current number set: [32, 39], target: 40, just two numbers left.\n     |- Try 32 + 39 = 71. Evaluate 71 != 40, drop this branch.\n     |- Try '`
- **dense B w4kv4** `Bs05|66` FP 1.000 (correct_trace, 436 tok, first margin 3.0) vs arm 1.000 (correct_trace, 428 tok, first margin 5.88, mean margin 18.70, tokens with margin<1: 1)
  - FP tail: `'step: 72 - 36 = 36  \nThe step before: 56 + 16 = 72  \nThe first step: 40 + 16 = 56  \n\nOutput the solution in the required format:  \n<Solution>  \n40 + 16 = 56  \n56 + 16 = 72  \n72 - 36 = 36  \n</Solution>'`
  - arm tail: `'solution:\nFinal step: 72 - 36 = 36\nThe step before: 56 + 16 = 72\nThe first step: 40 + 16 = 56\n\nOutput the solution in the required format:\n<Solution>\n40 + 16 = 56\n56 + 16 = 72\n72 - 36 = 36\n</Solution>'`
- **dense B w4kv2** `Bs05|27` FP 1.000 (correct_trace, 537 tok, first margin 4.5) vs arm 0.000 (capped, 768 tok, first margin 6.62, mean margin 15.40, tokens with margin<1: 5)
  - FP tail: `"ow we have found the target, let's trace back the solution:\nFinal step: 1 + 39 = 40\nThe step before: 17 - 16 = 1\nThe first step: 15 + 1 = 16\n\n<Solution>\n15 + 1 = 16\n17 - 16 = 1\n1 + 39 = 40\n</Solution>"`
  - arm tail: `'   |- Pick two numbers (32, 39) (numbers left: [1]). Try possible operations.\n    |- Try 32 + 39 = 71. Add 71 to the number set. Current number set: [71, 1], target: 40, just two numbers left.\n     |-'`
- **dense B w4kv2** `Bs05|66` FP 1.000 (correct_trace, 436 tok, first margin 3.0) vs arm 1.000 (correct_trace, 428 tok, first margin 5.88, mean margin 17.18, tokens with margin<1: 0)
  - FP tail: `'step: 72 - 36 = 36  \nThe step before: 56 + 16 = 72  \nThe first step: 40 + 16 = 56  \n\nOutput the solution in the required format:  \n<Solution>  \n40 + 16 = 56  \n56 + 16 = 72  \n72 - 36 = 36  \n</Solution>'`
  - arm tail: `'solution:\nFinal step: 72 - 36 = 36\nThe step before: 56 + 16 = 72\nThe first step: 16 + 40 = 56\n\nOutput the solution in the required format:\n<Solution>\n16 + 40 = 56\n56 + 16 = 72\n72 - 36 = 36\n</Solution>'`
