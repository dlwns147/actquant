- naive4 tf: 7/200 non-finite nll (a target token with prob 0); finite mean 1.3635 over 193
- naive4 lookup: 1/200 non-finite nll (a target token with prob 0); finite mean 2.0515 over 199
- uni4 - naive4 tf NLL over finite items: -1.2028 (SE 0.0186, n 193)

### Free-running accuracy by level

| level | n | fp | uni4 | uni4p | gga4_eq | gga4 | uni6 | uni6p | gga6_eq | gga6 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 17 | 0.88 | 0.88 | 0.88 | 0.88 | 0.94 | 0.88 | 0.88 | 0.88 | 0.88 |
| 2 | 31 | 0.97 | 0.94 | 0.94 | 0.97 | 0.97 | 0.97 | 0.97 | 0.94 | 0.97 |
| 3 | 41 | 0.88 | 0.85 | 0.80 | 0.85 | 0.90 | 0.85 | 0.85 | 0.88 | 0.90 |
| 4 | 55 | 0.76 | 0.62 | 0.67 | 0.67 | 0.64 | 0.76 | 0.71 | 0.73 | 0.76 |
| 5 | 56 | 0.52 | 0.39 | 0.39 | 0.41 | 0.46 | 0.48 | 0.39 | 0.48 | 0.43 |

### Free-running accuracy by subject

| subject | n | fp | uni4 | uni4p | gga4_eq | gga4 | uni6 | uni6p | gga6_eq | gga6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Algebra | 49 | 0.98 | 0.92 | 0.92 | 0.90 | 0.88 | 0.98 | 0.92 | 0.98 | 0.96 |
| Counting & Probability | 19 | 0.74 | 0.58 | 0.63 | 0.58 | 0.68 | 0.68 | 0.63 | 0.68 | 0.63 |
| Geometry | 15 | 0.53 | 0.47 | 0.53 | 0.53 | 0.47 | 0.47 | 0.53 | 0.53 | 0.53 |
| Intermediate Algebra | 35 | 0.51 | 0.37 | 0.34 | 0.40 | 0.49 | 0.49 | 0.43 | 0.46 | 0.54 |
| Number Theory | 24 | 0.96 | 0.88 | 0.92 | 0.83 | 0.88 | 0.92 | 0.88 | 0.83 | 0.92 |
| Prealgebra | 34 | 0.82 | 0.76 | 0.76 | 0.88 | 0.85 | 0.82 | 0.82 | 0.82 | 0.82 |
| Precalculus | 24 | 0.54 | 0.50 | 0.46 | 0.54 | 0.58 | 0.58 | 0.50 | 0.58 | 0.50 |

### Teacher-forced gga4-uni4 NLL by trace length (n_tok)

| n_tok bin | n | mean diff | gga4 better |
|---|---|---|---|
| [0,1024) | 1 | -0.0024 | 1/1 |
| [1024,2048) | 21 | -0.0104 | 21/21 |
| [2048,1000000000) | 178 | -0.0119 | 168/178 |

### Free-running gga4 vs uni4: transitions and examples

- (uni4 ftype -> gga4 ftype) counts where they differ: correct->length_cap: 3, correct->no_answer: 2, correct->wrong_answer: 1, length_cap->correct: 13, length_cap->wrong_answer: 1, wrong_answer->correct: 2
- **win** idx 17 (Precalculus, L4), gold `\pi`:
  - gga4: pred `\pi`, correct, 855 tok, tf NLL 0.2515, KL 0.0287: "The smallest positive value in this sequence is when $k=0$.  Thus, the smallest possible positive value for $c$ is $\pi$.  ### Conclusion  The function is $y = 2\sin(3x + c) + 1$. From the graph/code, the phase shift corresponds to an argument of $3x + \pi$. The general solution for the phase constant is $c = \pi + 2k\pi$. The smallest positive value occurs at $k=0$, giving $c = \pi$.  \boxed{\pi}"
  - uni4: pred `None`, length_cap, 1536 tok, tf NLL 0.2601, KL 0.0423: " $x=0$, $y' = 6 \cos(c)$. From the graph, at $x=0$, the function is at the midline ($y=1$). Is it increasing or decreasing? Looking at the code's function $f(x) = 2\sin(3x + \pi) + 1$: $f(0) = 1$. $f'(0) = 6\cos(\pi) = -6$. So the function is decreasing at $x=0$. In the provided graph, at $x=0$, the curve is at $y=1$. Since the sine wave goes from a minimum at $x=-\frac{\pi}{2}$ (where $3(-\frac{\"
- **win** idx 378 (Prealgebra, L3), gold `3`:
  - gga4: pred `3`, correct, 876 tok, tf NLL 0.0887, KL 0.0112: "4$ (i.e., 2, 3, 5, 7).       - Not divisible by 2 (odd).       - Sum of digits $7+1=8$, not divisible by 3.       - Doesn't end in 0 or 5, not divisible by 5.       - $71 = 7 \times 10 + 1$, not divisible by 7.       - **71 is prime**.     - **80**: Even number. Not prime.  4.  **Count the primes found**:     The prime numbers identified are 17, 53, and 71.     There are 3 such numbers.  \boxed{3}"
  - uni4: pred `2`, wrong_answer, 1005 tok, tf NLL 0.0991, KL 0.0291: " Not divisible by 2 (odd).       - Sum of digits $7+1=8$, not divisible by 3.       - Doesn't end in 0 or 5, so not divisible by 5.       - $71 \div 7 \approx 10.14$, not an integer.       - Therefore, 71 is a prime number.     - **80**: Divisible by 2 and 5. Not prime.  5.  **Count the primes found**:     The prime numbers identified are 17 and 71.     There are exactly 2 such numbers.  \boxed{2}"
- **loss** idx 242 (Algebra, L5), gold `\$32,\!348`:
  - gga4: pred `32277`, wrong_answer, 532 tok, tf NLL 0.1772, KL 0.0230: "= 24000 \times (1.01)^{30} $$  **Step 4: Calculate the value.** First, calculate $(1.01)^{30}$: $$ (1.01)^{30} \approx 1.34488901 $$  Now, multiply by the principal: $$ A \approx 24000 \times 1.34488901 $$ $$ A \approx 32277.33624 $$  **Step 5: Round to the nearest whole number.** The calculated value is approximately $32,277.34$. Rounding to the nearest whole number gives $32,277$.  \boxed{32277}"
  - uni4: pred `32348`, correct, 531 tok, tf NLL 0.1965, KL 0.0491: "1)^{30} \approx 1.3478489$$  Now, multiply by the principal: $$A = 24000 \times 1.3478489$$ $$A \approx 32348.3744$$  **Step 5: Round to the nearest whole number.** The calculated value is approximately $32,348.37$. Rounding to the nearest whole number gives $32,348$.  **Conclusion:** The total number of dollars in the investment at the end of five years is approximately $\$32,348$.  \boxed{32348}"

### Free-running gga6 vs uni6: transitions and examples

- (uni6 ftype -> gga6 ftype) counts where they differ: correct->length_cap: 8, length_cap->correct: 6, wrong_answer->correct: 1, wrong_answer->length_cap: 1
- **win** idx 108 (Intermediate Algebra, L3), gold `2`:
  - gga6: pred `2`, correct, 1296 tok, tf NLL 0.1357, KL 0.0017: "is are at $(\pm 1/\sqrt{2}, 0)$. The circle centered at origin with radius $R = 1/\sqrt{2}$ passes through the foci and the vertices on the x-axis. The tangent to the ellipse at $(\pm 1/\sqrt{2}, 0)$ is vertical ($x = \pm 1/\sqrt{2}$). The tangent to the circle at $(\pm 1/\sqrt{2}, 0)$ is also vertical. Thus, the circle is tangent to the ellipse at these two points. The condition holds.  \boxed{2}"
  - uni6: pred `None`, length_cap, 1536 tok, tf NLL 0.1460, KL 0.0073: "e must ensure that the circle is indeed *tangent* to the ellipse at these points, not just intersecting. With $k=2$, the ellipse is $\frac{x^2}{1/2} + y^2 = 1$, or $2x^2 + y^2 = 1$. The foci are at $c = \sqrt{1 - 1/2} = \frac{1}{\sqrt{2}}$. So $F_1(0, \frac{1}{\sqrt{2}})$ and $F_2(0, -\frac{1}{\sqrt{2}})$. The circle passes through the foci and has center $(0,0)$. Its radius is $R = c = \frac{1}{\"
- **win** idx 89 (Number Theory, L4), gold `21`:
  - gga6: pred `21`, correct, 1327 tok, tf NLL 0.1013, KL 0.0010: " 50 = 1050$, $21 \times 9 = 189$; $2100+1050+189 = 3339$) - $2961 \div 21$: $2961 = 21 \times 141$. (Correct, $21 \times 140 = 2940$, $2961-2940=21$) - $1491 \div 21$: $1491 = 21 \times 71$. (Correct, $21 \times 70 = 1470$, $1491-1470=21$)  Since the GCD of the first two is $63$, and the GCD of $63$ and the third number is $21$, the greatest common divisor of all three numbers is $21$.  \boxed{21}"
  - uni6: pred `None`, length_cap, 1536 tok, tf NLL 0.1035, KL 0.0042: "ctorize 2961**:     Sum of digits: $2+9+6+1 = 18$. Divisible by $9$.     $2961 \div 9 = 329$.     $329 \div 7 = 47$.     So, $2961 = 9 \times 7 \times 47 = 3^2 \times 7 \times 47$.  3.  **Factorize 1491**:     Sum of digits: $1+4+9+1 = 15$. Divisible by $3$.     $1491 \div 3 = 497$.     $497 \div 7 = 71$.     So, $1491 = 3 \times 7 \times 71$.  **Find the common factors:** -   $3339 = 3^2 \times 7"
- **loss** idx 26 (Counting & Probability, L5), gold `144`:
  - gga6: pred `None`, length_cap, 1536 tok, tf NLL 0.1699, KL 0.0019: "ndition "R and T sit next to each other" means they are adjacent.     If we have the block $R-P-T$, R and T are at the ends of the block. They are not adjacent unless the block wraps around or there are only 3 people. With 7 people, R and T are separated by P. Thus, it is impossible for all three pairs to be adjacent simultaneously in a linear arrangement of a block.     So $|S_1 \cap S_2 \cap S_3"
  - uni6: pred `144`, correct, 1032 tok, tf NLL 0.1744, KL 0.0089: "tes 4 slots. We need to place 3 restricted people such that no two are adjacent. Since the slots are separated by the non-restricted people, placing one person in each slot ensures no adjacency. 3. We need to choose 3 slots out of 4: $\binom{4}{3} = 4$ ways. 4. Arrange the 3 restricted people in the chosen slots: $3! = 6$ ways. 5. Total = $6 \times 4 \times 6 = 144$.  The logic holds.  \boxed{144}"

### Lookups: margin and p(gold first token), by length

| arm | margin 4096 | p_gold 4096 | margin 8192 | p_gold 8192 | margin 16384 | p_gold 16384 | min margin |
|---|---|---|---|---|---|---|---|
| fp | 7.44 | 0.9809 | 6.88 | 0.9785 | 6.70 | 0.9705 | 0.62 |
| uni4 | 7.69 | 0.9856 | 7.23 | 0.9848 | 7.16 | 0.9834 | 1.75 |
| uni4p | 7.76 | 0.9860 | 7.31 | 0.9848 | 7.20 | 0.9783 | 0.88 |
| gga4_eq | 8.46 | 0.9884 | 8.00 | 0.9877 | 7.77 | 0.9873 | 2.25 |
| gga4 | 8.41 | 0.9892 | 8.06 | 0.9889 | 7.86 | 0.9880 | 3.12 |
| uni6 | 7.44 | 0.9822 | 6.92 | 0.9789 | 6.77 | 0.9729 | 1.00 |
| uni6p | 7.47 | 0.9827 | 6.89 | 0.9786 | 6.78 | 0.9725 | 0.88 |
| gga6_eq | 7.56 | 0.9833 | 6.98 | 0.9803 | 6.88 | 0.9726 | 0.88 |
| gga6 | 7.53 | 0.9832 | 6.95 | 0.9799 | 6.81 | 0.9722 | 0.75 |
| naive4 | 2.48 | 0.5178 | nan | nan | 1.46 | 0.4244 | -8.75 |
- **gga4 best vs uni4** s490491-9 L4096, gold `gray crab`: gga4 " gray crab." nll 0.0396 margin 3.38; uni4 " gray crab." nll 0.1841 margin 1.75; naive4 " gray crab." (correct)
- **gga4 worst vs uni4** s490491-185 L16384, gold `frozen horse`: gga4 " frozen horse." nll 0.0424 margin 3.38; uni4 " frozen horse." nll 0.0108 margin 5.12; naive4 " frozened horse." (malformed)
- naive4 malformed s490491-12 L4096, gold `sharp bee`: " not mentioned in the text provided" margin 0.1875
- naive4 malformed s490491-18 L4096, gold `young horse`: " not present in the text." margin 0.8125
- naive4 gen repetition idx 17: "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
