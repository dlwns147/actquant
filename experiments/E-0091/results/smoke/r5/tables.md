## Per model x cell x arm x split

| model | cell | arm | split | n | score | finish | tok mean | tok med | cell-specific | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | A | fp16 | smoke | 2 | 0.095 | 0.000 | 768 | 768 | P 0.083 R 0.111 R1st 0.100 R2nd 0.125 | {'capped': 2} |
| dense | A | w4kv4 | smoke | 2 | 0.059 | 0.000 | 768 | 768 | P 0.052 R 0.069 R1st 0.100 R2nd 0.028 | {'capped': 2} |
| dense | A | w4kv2 | smoke | 2 | 0.000 | 0.000 | 768 | 768 | P 0.000 R 0.000 R1st 0.000 R2nd 0.000 | {'capped_loop': 2} |
| dense | A | knap5.155 | smoke | 2 | 0.000 | 0.000 | 768 | 768 | P 0.000 R 0.000 R1st 0.000 R2nd 0.000 | {'capped_loop': 1, 'capped': 1} |
| dense | A | grid5.155 | smoke | 2 | 0.000 | 0.000 | 768 | 768 | P 0.000 R 0.000 R1st 0.000 R2nd 0.000 | {'capped_loop': 2} |
| dense | B | fp16 | smoke | 2 | 1.000 | 1.000 | 492 | 492 | partial 1.000 len/gold med 1.02 {'correct_trace': 2, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 0} gold>cap 0 | {'correct_trace': 2} |
| dense | B | w4kv4 | smoke | 2 | 1.000 | 1.000 | 478 | 478 | partial 1.000 len/gold med 0.99 {'correct_trace': 2, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 0} gold>cap 0 | {'correct_trace': 2} |
| dense | B | w4kv2 | smoke | 2 | 0.500 | 0.500 | 598 | 598 | partial 0.500 len/gold med 1.21 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 1} gold>cap 0 | {'correct_trace': 1, 'capped_loop': 1} |
| dense | B | knap5.155 | smoke | 2 | 0.000 | 1.000 | 40 | 40 | partial 0.000 len/gold med 0.08 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 2, 'capped': 0} gold>cap 0 | {'wrong_no_trace': 2} |
| dense | B | grid5.155 | smoke | 2 | 0.000 | 0.000 | 768 | 768 | partial 0.000 len/gold med 1.61 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 2} gold>cap 0 | {'capped': 2} |
| hybrid | A | fp | smoke | 2 | 0.108 | 0.000 | 768 | 768 | P 0.250 R 0.069 R1st 0.135 R2nd 0.000 | {'capped': 2} |
| hybrid | A | kv4 | smoke | 2 | 0.106 | 0.000 | 768 | 768 | P 0.233 R 0.069 R1st 0.135 R2nd 0.000 | {'capped': 2} |
| hybrid | A | kv2 | smoke | 2 | 0.106 | 0.000 | 768 | 768 | P 0.233 R 0.069 R1st 0.135 R2nd 0.000 | {'capped': 2} |
| hybrid | B | fp | smoke | 2 | 0.500 | 0.500 | 642 | 642 | partial 0.500 len/gold med 1.35 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 1} gold>cap 0 | {'correct_trace': 1, 'capped': 1} |
| hybrid | B | kv4 | smoke | 2 | 0.500 | 0.500 | 600 | 600 | partial 0.500 len/gold med 1.19 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 1} gold>cap 0 | {'capped': 1, 'correct_trace': 1} |
| hybrid | B | kv2 | smoke | 2 | 0.000 | 0.000 | 768 | 768 | partial 0.000 len/gold med 1.57 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 2} gold>cap 0 | {'capped': 1, 'capped_loop': 1} |

## Paired FP - arm (main split only; 95% bootstrap: cell A by website, cell B by item)

| model | cell | arm | n | clusters | FP score | arm score | gap | 95% | FP finish | arm finish | finish gap | 95% | median tokens arm/FP (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Largest-loss examples (2 per model x cell x arm, main split: FP score - arm score, then longer output)

- **dense A w4kv4** `As|W111_2k_1_filtered` FP 0.190 (capped, 768 tok, first margin 3.0) vs arm 0.091 (capped, 768 tok, first margin 0.5, mean margin 19.40, tokens with margin<1: 3)
  - FP tail: `'Greenwich, CT\tVal Blavatnik, Olga Blavatnik, Andrea M Devlin, Larisa Blavatnik\nJack Halvery Mars\tCanton, MI\t80+\tLivonia, MI, Detroit, MI\tMelissa Amy Israel, Michele Renee Lundberg, Madeline Joyce Mars'`
  - arm tail: `' Scott, Donald Wade Scott II, Donna Jean Scott, Mitchell Gregory Scott\nCharles Frederick Koch\tLake Orion, MI\t80+\tMission, TX, Palmview, TX, Pontiac, MI\tCharles Fredirich Koch, Martha Marie Koch, Peggy'`
- **dense A w4kv4** `As|W111_2k_1` FP 0.000 (capped, 768 tok, first margin 2.75) vs arm 0.027 (capped, 768 tok, first margin 2.5, mean margin 19.95, tokens with margin<1: 3)
  - FP tail: `'ames Alexander Walton\nAlice F Walton\tFerndale, MI\t80+\t\t80+\tBaltimore, MD, Detroit, MI, Augusta, WV\t\t, Mary F Driscoll, Juanita Payne, Regina Marchelle Payne, Juanita P Thompson, James Alexander Walton'`
  - arm tail: `'es Zhiyan Huang\tTroy, MI\t50s\tN/A\tN/A\tN/A\nRachel Dallas-Cecelia Dalio\tOrtonville, MI\t20s\tN/A\tN/A\tN/A\nThomas P Peterffy\tPalm Beach, FL\t70s\tN/A\tN/A\tN/A\nRamona Kay Pera\tLawrence, MI\t70s\tN/A\tN/A\tN/A\nErnest'`
- **dense A w4kv2** `As|W111_2k_1_filtered` FP 0.190 (capped, 768 tok, first margin 3.0) vs arm 0.000 (capped_loop, 768 tok, first margin 0.5, mean margin 12.22, tokens with margin<1: 25)
  - FP tail: `'Greenwich, CT\tVal Blavatnik, Olga Blavatnik, Andrea M Devlin, Larisa Blavatnik\nJack Halvery Mars\tCanton, MI\t80+\tLivonia, MI, Detroit, MI\tMelissa Amy Israel, Michele Renee Lundberg, Madeline Joyce Mars'`
  - arm tail: `'y F Driscoll,\xa0Juanita Payne,\xa0Juanita P Thompson,\xa0James Alexander Walton\t,\xa0Mary F Driscoll,\xa0Juanita Payne,\xa0Juanita P Thompson,\xa0James Alexander Walton,\xa0Mary F Driscoll,\xa0Juanita Payne,\xa0Juanita P Thompson'`
- **dense A w4kv2** `As|W111_2k_1` FP 0.000 (capped, 768 tok, first margin 2.75) vs arm 0.000 (capped_loop, 768 tok, first margin 2.5, mean margin 11.21, tokens with margin<1: 12)
  - FP tail: `'ames Alexander Walton\nAlice F Walton\tFerndale, MI\t80+\t\t80+\tBaltimore, MD, Detroit, MI, Augusta, WV\t\t, Mary F Driscoll, Juanita Payne, Regina Marchelle Payne, Juanita P Thompson, James Alexander Walton'`
  - arm tail: `', Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX, Kell, TX'`
- **dense A knap5.155** `As|W111_2k_1_filtered` FP 0.190 (capped, 768 tok, first margin 3.0) vs arm 0.000 (capped_loop, 768 tok, first margin 4.5, mean margin 11.55, tokens with margin<1: 1)
  - FP tail: `'Greenwich, CT\tVal Blavatnik, Olga Blavatnik, Andrea M Devlin, Larisa Blavatnik\nJack Halvery Mars\tCanton, MI\t80+\tLivonia, MI, Detroit, MI\tMelissa Amy Israel, Michele Renee Lundberg, Madeline Joyce Mars'`
  - arm tail: `' Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX, San Antonio, TX,'`
- **dense A knap5.155** `As|W111_2k_1` FP 0.000 (capped, 768 tok, first margin 2.75) vs arm 0.000 (capped, 768 tok, first margin 2.25, mean margin 18.03, tokens with margin<1: 5)
  - FP tail: `'ames Alexander Walton\nAlice F Walton\tFerndale, MI\t80+\t\t80+\tBaltimore, MD, Detroit, MI, Augusta, WV\t\t, Mary F Driscoll, Juanita Payne, Regina Marchelle Payne, Juanita P Thompson, James Alexander Walton'`
  - arm tail: `', MI\t20s\t\tN/A\t\tN/A\nThomas P Peterffy\tPalm Beach, FL\t70s\t\tN/A\t\tN/A\nRamona Kay Pera\tLawrence, MI\t70s\t\tN/A\t\tN/A\nErnest C Garcia\tBay City, MI\t50s\t\tN/A\t\tN/A\nDonald Jacob Newhouse\tTraverse City, MI\t40s\t\tN/A'`
- **dense A grid5.155** `As|W111_2k_1_filtered` FP 0.190 (capped, 768 tok, first margin 3.0) vs arm 0.000 (capped_loop, 768 tok, first margin 8.38, mean margin 14.43, tokens with margin<1: 0)
  - FP tail: `'Greenwich, CT\tVal Blavatnik, Olga Blavatnik, Andrea M Devlin, Larisa Blavatnik\nJack Halvery Mars\tCanton, MI\t80+\tLivonia, MI, Detroit, MI\tMelissa Amy Israel, Michele Renee Lundberg, Madeline Joyce Mars'`
  - arm tail: `'\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t'`
- **dense A grid5.155** `As|W111_2k_1` FP 0.000 (capped, 768 tok, first margin 2.75) vs arm 0.000 (capped_loop, 768 tok, first margin 5.0, mean margin 13.05, tokens with margin<1: 26)
  - FP tail: `'ames Alexander Walton\nAlice F Walton\tFerndale, MI\t80+\t\t80+\tBaltimore, MD, Detroit, MI, Augusta, WV\t\t, Mary F Driscoll, Juanita Payne, Regina Marchelle Payne, Juanita P Thompson, James Alexander Walton'`
  - arm tail: `'\tN/A\nJames S Ballmer\t\tHolland, MI, Pueblo, CO, Alpena, MI\t\tN/A\t\tN/A\t\tN/A\nJames Stephen Ballmer\t\tAlpena, MI, Pueblo, CO, Holland, MI, Grand Rapids, MI, Alpena, MI\t\tN/A\t\tN/A\t\tN/A\nMichael James Bloomberg'`
- **dense B w4kv4** `Bs05|27` FP 1.000 (correct_trace, 548 tok, first margin 4.5) vs arm 1.000 (correct_trace, 536 tok, first margin 6.62, mean margin 18.27, tokens with margin<1: 4)
  - FP tail: `" the target, let's trace back the solution:  \nFinal step: 1 + 39 = 40  \nThe step before: 17 - 16 = 1  \nThe first step: 15 + 1 = 16  \n\n<Solution>  \n15 + 1 = 16  \n17 - 16 = 1  \n1 + 39 = 40  \n</Solution>"`
  - arm tail: `"ow we have found the target, let's trace back the solution:\nFinal step: 1 + 39 = 40\nThe step before: 17 - 16 = 1\nThe first step: 15 + 1 = 16\n\n<Solution>\n15 + 1 = 16\n17 - 16 = 1\n1 + 39 = 40\n</Solution>"`
- **dense B w4kv4** `Bs05|66` FP 1.000 (correct_trace, 436 tok, first margin 3.0) vs arm 1.000 (correct_trace, 420 tok, first margin 5.88, mean margin 18.77, tokens with margin<1: 1)
  - FP tail: `'step: 72 - 36 = 36  \nThe step before: 56 + 16 = 72  \nThe first step: 40 + 16 = 56  \n\nOutput the solution in the required format:  \n<Solution>  \n40 + 16 = 56  \n56 + 16 = 72  \n72 - 36 = 36  \n</Solution>'`
  - arm tail: `"have found the target, let's trace back the solution:\nFinal step: 72 - 36 = 36\nThe step before: 56 + 16 = 72\nThe first step: 40 + 16 = 56\n\n<Solution>\n40 + 16 = 56\n56 + 16 = 72\n72 - 36 = 36\n</Solution>"`
- **dense B w4kv2** `Bs05|27` FP 1.000 (correct_trace, 548 tok, first margin 4.5) vs arm 0.000 (capped_loop, 768 tok, first margin 6.62, mean margin 15.65, tokens with margin<1: 4)
  - FP tail: `" the target, let's trace back the solution:  \nFinal step: 1 + 39 = 40  \nThe step before: 17 - 16 = 1  \nThe first step: 15 + 1 = 16  \n\n<Solution>  \n15 + 1 = 16  \n17 - 16 = 1  \n1 + 39 = 40  \n</Solution>"`
  - arm tail: `'s a decimal, drop this branch.\n    |- Try 32 / 1 = 32. Add 32 to the number set. Current number set: [32, 39], target: 40, just two numbers left.\n     |- Try 32 + 39 = 71. Evaluate 71 != 40, drop this'`
- **dense B w4kv2** `Bs05|66` FP 1.000 (correct_trace, 436 tok, first margin 3.0) vs arm 1.000 (correct_trace, 428 tok, first margin 5.88, mean margin 17.94, tokens with margin<1: 1)
  - FP tail: `'step: 72 - 36 = 36  \nThe step before: 56 + 16 = 72  \nThe first step: 40 + 16 = 56  \n\nOutput the solution in the required format:  \n<Solution>  \n40 + 16 = 56  \n56 + 16 = 72  \n72 - 36 = 36  \n</Solution>'`
  - arm tail: `'solution:\nFinal step: 72 - 36 = 36\nThe step before: 56 + 16 = 72\nThe first step: 16 + 40 = 56\n\nOutput the solution in the required format:\n<Solution>\n16 + 40 = 56\n56 + 16 = 72\n72 - 36 = 36\n</Solution>'`
- **dense B knap5.155** `Bs05|66` FP 1.000 (correct_trace, 436 tok, first margin 3.0) vs arm 0.000 (wrong_no_trace, 40 tok, first margin 9.62, mean margin 20.98, tokens with margin<1: 1)
  - FP tail: `'step: 72 - 36 = 36  \nThe step before: 56 + 16 = 72  \nThe first step: 40 + 16 = 56  \n\nOutput the solution in the required format:  \n<Solution>  \n40 + 16 = 56  \n56 + 16 = 72  \n72 - 36 = 36  \n</Solution>'`
  - arm tail: `'<Solution>\n16 + 16 = 32  \n32 + 36 = 68  \n68 - 40 = 28  \n</Solution>'`
- **dense B knap5.155** `Bs05|27` FP 1.000 (correct_trace, 548 tok, first margin 4.5) vs arm 0.000 (wrong_no_trace, 39 tok, first margin 8.5, mean margin 16.17, tokens with margin<1: 2)
  - FP tail: `" the target, let's trace back the solution:  \nFinal step: 1 + 39 = 40  \nThe step before: 17 - 16 = 1  \nThe first step: 15 + 1 = 16  \n\n<Solution>  \n15 + 1 = 16  \n17 - 16 = 1  \n1 + 39 = 40  \n</Solution>"`
  - arm tail: `'<Solution>\n17 + 1 = 18\n15 + 18 = 33\n39 + 33 = 72\n</Solution>'`
- **dense B grid5.155** `Bs05|66` FP 1.000 (correct_trace, 436 tok, first margin 3.0) vs arm 0.000 (capped, 768 tok, first margin 1.12, mean margin 16.57, tokens with margin<1: 3)
  - FP tail: `'step: 72 - 36 = 36  \nThe step before: 56 + 16 = 72  \nThe first step: 40 + 16 = 56  \n\nOutput the solution in the required format:  \n<Solution>  \n40 + 16 = 56  \n56 + 16 = 72  \n72 - 36 = 36  \n</Solution>'`
  - arm tail: `' |- Try 52 - 40 = 12. Evaluate 12 != 36, drop this branch.\n     |- Try 52 * 40 = 2080. 2080 exceeds the maximum intermediate result, drop this branch.\n     |- Try 52 / 40 = 1.3. 1.3 is a decimal, drop'`
- **dense B grid5.155** `Bs05|27` FP 1.000 (correct_trace, 548 tok, first margin 4.5) vs arm 0.000 (capped, 768 tok, first margin 1.38, mean margin 18.07, tokens with margin<1: 5)
  - FP tail: `" the target, let's trace back the solution:  \nFinal step: 1 + 39 = 40  \nThe step before: 17 - 16 = 1  \nThe first step: 15 + 1 = 16  \n\n<Solution>  \n15 + 1 = 16  \n17 - 16 = 1  \n1 + 39 = 40  \n</Solution>"`
  - arm tail: `'72 != 40, drop this branch.\n     |- Try 55 - 17 = 38. Evaluate 38 != 40, drop this branch.\n     |- Try 55 * 17 = 935. 935 exceeds the maximum intermediate result, drop this branch.\n     |- Try 55 / 17'`
- **hybrid A kv4** `As|W237_2k_2` FP 0.215 (capped, 768 tok, first margin 5.12) vs arm 0.212 (capped, 768 tok, first margin 4.69, mean margin 11.16, tokens with margin<1: 6)
  - FP tail: `'t into their library. Rebound (If you cast this spell from your hand, exile it as it resolves. At the beginning of your next upkeep, you may cast this card from exile without paying its mana cost.)\n受福'`
  - arm tail: `'is spell from your hand, exile it as it resolves. At the beginning of your next upkeep, you may cast this card from exile without paying its mana cost.)\n受福歇息 (Blessed Respite)\tInstant\tTarget player sh'`
- **hybrid A kv4** `As|W237_2k_2_filtered` FP 0.000 (capped, 768 tok, first margin 1.31) vs arm 0.000 (capped, 768 tok, first margin 1.31, mean margin 10.09, tokens with margin<1: 9)
  - FP tail: `'洛斯示石\tBoros Cluestone\t<img alt="Tap"/>: Add <img alt="Red"/> or <img alt="White"/>. <img alt="Red"/><img alt="White"/>, <img alt="Tap"/>, Sacrifice Boros Cluestone: Draw a card.\n波洛斯精兵\tBoros Elite\tN/A\n波'`
  - arm tail: `" creature's power.\n波洛斯驻防地\tInstant\tBoros Garrison enters the battlefield tapped. When Boros Garrison enters the battlefield, return a land you control to its owner's hand. Tap: Add Red or White.\n波洛斯公会门"`
- **hybrid A kv2** `As|W237_2k_2` FP 0.215 (capped, 768 tok, first margin 5.12) vs arm 0.212 (capped, 768 tok, first margin 4.69, mean margin 8.82, tokens with margin<1: 6)
  - FP tail: `'t into their library. Rebound (If you cast this spell from your hand, exile it as it resolves. At the beginning of your next upkeep, you may cast this card from exile without paying its mana cost.)\n受福'`
  - arm tail: `'d, exile it as it resolves. At the beginning of your next upkeep, you may cast this card from exile without paying its mana cost.)\n受福歇息 (Blessed Respite)\tInstant\tTarget player shuffles their graveyard'`
- **hybrid A kv2** `As|W237_2k_2_filtered` FP 0.000 (capped, 768 tok, first margin 1.31) vs arm 0.000 (capped, 768 tok, first margin 1.31, mean margin 8.24, tokens with margin<1: 11)
  - FP tail: `'洛斯示石\tBoros Cluestone\t<img alt="Tap"/>: Add <img alt="Red"/> or <img alt="White"/>. <img alt="Red"/><img alt="White"/>, <img alt="Tap"/>, Sacrifice Boros Cluestone: Draw a card.\n波洛斯精兵\tBoros Elite\tN/A\n波'`
  - arm tail: `'s +2/+2 until end of turn.\n波洛斯怒火盾\tInstant\tPrevent all combat damage that would be dealt by target attacking or blocking creature this turn. If Red was spent to cast this spell, Boros Fury-Shield deals'`
- **hybrid B kv4** `Bs05|27` FP 1.000 (correct_trace, 517 tok, first margin 1.38) vs arm 0.000 (capped, 768 tok, first margin 0.38, mean margin 10.93, tokens with margin<1: 6)
  - FP tail: `')\n  - 56 - 15 = 41 (Integer, Positive, <= 2000)\n  - 41 - 1 = 40 (Integer, Positive, <= 2000)\n- Target reached: 40.\n\nThe solution is valid.\n\n<Solution>\n39 + 17 = 56\n56 - 15 = 41\n41 - 1 = 40\n</Solution>'`
  - arm tail: `' 17 = 72. Evaluate 72 != 40, drop this branch.\n     |- Try 55 - 17 = 38. Evaluate 38 != 40, drop this branch.\n     |- Try 55 * 17 = 935. 935 exceeds the maximum intermediate result, drop this branch.\n'`
- **hybrid B kv4** `Bs05|66` FP 0.000 (capped, 768 tok, first margin 0.62) vs arm 1.000 (correct_trace, 432 tok, first margin 0.25, mean margin 11.49, tokens with margin<1: 3)
  - FP tail: `'. $16 + 16 = 32$.\n   - New set: [32, 40, 36].\n3. Pick 32 and 40. $40 - 32 = 8$. (Must use larger first: 40 - 32).\n   - New set: [8, 36].\n4. Pick 8 and 36. $36 - 8 = 28$. No, target is 36.\n   Wait, the'`
  - arm tail: `'solution:\nFinal step: 72 - 36 = 36\nThe step before: 56 + 16 = 72\nThe first step: 40 + 16 = 56\n\nOutput the solution in the required format:\n<Solution>\n40 + 16 = 56\n56 + 16 = 72\n72 - 36 = 36\n</Solution>'`
- **hybrid B kv2** `Bs05|27` FP 1.000 (correct_trace, 517 tok, first margin 1.38) vs arm 0.000 (capped, 768 tok, first margin 0.38, mean margin 9.98, tokens with margin<1: 15)
  - FP tail: `')\n  - 56 - 15 = 41 (Integer, Positive, <= 2000)\n  - 41 - 1 = 40 (Integer, Positive, <= 2000)\n- Target reached: 40.\n\nThe solution is valid.\n\n<Solution>\n39 + 17 = 56\n56 - 15 = 41\n41 - 1 = 40\n</Solution>'`
  - arm tail: `'s branch.\n     |- Try 1248 - 1 = 1247. Evaluate 1247 != 40, drop this branch.\n     |- Try 1248 * 1 = 1248. Evaluate 1248 != 40, drop this branch.\n     |- Try 1248 / 1 = 1248. Evaluate 1248 != 40, drop'`
- **hybrid B kv2** `Bs05|66` FP 0.000 (capped, 768 tok, first margin 0.62) vs arm 0.000 (capped_loop, 768 tok, first margin 0.25, mean margin 10.46, tokens with margin<1: 9)
  - FP tail: `'. $16 + 16 = 32$.\n   - New set: [32, 40, 36].\n3. Pick 32 and 40. $40 - 32 = 8$. (Must use larger first: 40 - 32).\n   - New set: [8, 36].\n4. Pick 8 and 36. $36 - 8 = 28$. No, target is 36.\n   Wait, the'`
  - arm tail: `' (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36), (16, 36),'`
